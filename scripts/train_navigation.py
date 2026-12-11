#!/usr/bin/env python3
"""Train prioritized Double DQN navigation over frozen tripod PPO."""
from __future__ import annotations
import argparse, csv, math, random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from mjrl.backend.resolve import resolve
from mjrl.backend.select import use_backend
from mjrl.navigation.dqn import DoubleDQN, ReplayBuffer
from mjrl.navigation.env import ACTIONS, ACTION_NAMES, NavigationEnv
import tasks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo-checkpoint',required=True,type=Path); p.add_argument('--resume',type=Path); p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--num-envs',type=int,default=1); p.add_argument('--action-repeat',type=int,default=25)
    p.add_argument('--backend',choices=('auto','warp','native'),default='auto')
    p.add_argument('--device',default='auto',help='auto, cpu, cuda:0, etc.; Warp CUDA is required to simulate on GPU')
    p.add_argument('--batch-size',type=int,default=128); p.add_argument('--replay-size',type=int,default=100000)
    p.add_argument('--per-alpha',type=float,default=.6,help='PER prioritization strength; 0 disables prioritization')
    p.add_argument('--per-beta-start',type=float,default=.4,help='initial PER importance-sampling correction')
    p.add_argument('--per-beta-steps',type=int,default=100000,help='low-level steps to anneal PER beta to 1')
    p.add_argument('--per-epsilon',type=float,default=1e-5,help='small positive priority offset')
    p.add_argument('--reward-progress-coef',type=float,default=1.0,
                   help='coefficient for distance progress reward')
    p.add_argument('--reward-heading-coef',type=float,default=0.3,
                   help='coefficient for cosine heading-alignment reward')
    p.add_argument('--reward-time-coef',type=float,default=0.001,
                   help='per-PPO-step time penalty coefficient')
    p.add_argument('--reward-goal-bonus',type=float,default=5.0,
                   help='bonus when the target is reached')
    p.add_argument('--reward-fall-penalty',type=float,default=5.0,
                   help='penalty when the robot falls')
    p.add_argument('--warmup',type=int,default=1000); p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--epsilon-start',type=float,default=1.)
    p.add_argument('--epsilon-end',type=float,default=.05); p.add_argument('--epsilon-decay-steps',type=int,default=50000)
    p.add_argument('--max-steps',type=int,default=400); p.add_argument('--save-every',type=int,default=25)
    p.add_argument('--log-every-steps',type=int,default=100,help='print progress every N low-level PPO control steps')
    p.add_argument('--out',type=Path,default=Path('logs/navigation')); p.add_argument('--seed',type=int,default=1)
    a=p.parse_args()
    if a.per_alpha < 0:
        p.error('--per-alpha must be nonnegative')
    if not 0 <= a.per_beta_start <= 1:
        p.error('--per-beta-start must be in [0, 1]')
    if a.per_beta_steps <= 0:
        p.error('--per-beta-steps must be positive')
    if a.per_epsilon <= 0:
        p.error('--per-epsilon must be positive')
    reward_values = {
        'reward-progress-coef': a.reward_progress_coef,
        'reward-heading-coef': a.reward_heading_coef,
        'reward-time-coef': a.reward_time_coef,
        'reward-goal-bonus': a.reward_goal_bonus,
        'reward-fall-penalty': a.reward_fall_penalty,
    }
    for name, value in reward_values.items():
        if not math.isfinite(value) or value < 0:
            p.error(f'--{name} must be finite and nonnegative')
    print('[navigation] reward coefficients: '
          f'progress={a.reward_progress_coef:g} heading={a.reward_heading_coef:g} '
          f'time={a.reward_time_coef:g} goal_bonus={a.reward_goal_bonus:g} '
          f'fall_penalty={a.reward_fall_penalty:g}', flush=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    res=resolve(a.backend,a.device,a.num_envs,training=True); print(res.banner(),flush=True); use_backend(res)
    if res.device.startswith('cuda'):
        print(f'[navigation] CUDA device: {torch.cuda.get_device_name(res.device)}',flush=True)
    else:
        print('[navigation] simulator device: CPU',flush=True)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg=tasks.load_env_cfg('jumper.tripod',play=True); cfg.scene.num_envs=a.num_envs; cfg.episode_length_s=1e9; cfg.auto_reset=False
    agent=tasks.load_agent_cfg('jumper.tripod'); env=ManagerBasedRlEnv(cfg=cfg,device=res.device)
    wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner_cls=tasks.load_runner_cls('jumper.tripod') or MjlabOnPolicyRunner
    runner=runner_cls(wrapped,asdict(agent),device=res.device)
    runner.load(str(a.ppo_checkpoint),load_cfg={'actor':True},strict=True,map_location=res.device)
    policy=runner.get_inference_policy(device=res.device); policy.eval()
    for param in runner.alg.actor.parameters(): param.requires_grad_(False)
    nav=NavigationEnv(
        wrapped, policy, a.action_repeat, max_steps=a.max_steps,
        reward_progress_coef=a.reward_progress_coef,
        reward_heading_coef=a.reward_heading_coef,
        reward_time_coef=a.reward_time_coef,
        reward_goal_bonus=a.reward_goal_bonus,
        reward_fall_penalty=a.reward_fall_penalty,
    )
    dqn=DoubleDQN(8,7,device=res.device,lr=a.lr,gamma=a.gamma)
    replay=ReplayBuffer(a.replay_size,alpha=a.per_alpha,priority_epsilon=a.per_epsilon)
    if a.resume:
      dqn.load(a.resume)
      print(f'[navigation] resumed {a.resume}; PER alpha={a.per_alpha:g} '
            f'beta={a.per_beta_start:g}->{1.:g}',flush=True)
    config=vars(a).copy(); config['ppo_checkpoint']=str(a.ppo_checkpoint)
    config['observation_dim']=8; config['action_count']=7
    config['action_table']=[list(command) for command in ACTIONS]
    config['action_names']=list(ACTION_NAMES)
    metrics=[]; control_steps=0; episodes_done=0; last_log_step=0
    episode_reward=torch.zeros(nav.n,device=nav.device)
    episode_success=torch.zeros(nav.n,device=nav.device,dtype=torch.bool)
    losses=[]; beta=a.per_beta_start; obs=nav.reset()
    try:
      while episodes_done<a.episodes:
        eps=max(a.epsilon_end,a.epsilon_start-(a.epsilon_start-a.epsilon_end)*control_steps/a.epsilon_decay_steps)
        actions=dqn.act(obs,eps)
        next_obs,rewards,dones,info=nav.step(actions)
        for lane in range(nav.n):
          replay.add(obs[lane].cpu(),int(actions[lane]),float(rewards[lane]),
                     next_obs[lane].cpu(),bool(dones[lane]),dqn.gamma**info['steps'])
        episode_reward+=rewards
        episode_success|=info['success']
        control_steps+=info['steps']*nav.n
        if len(replay)>=max(a.warmup,a.batch_size):
          beta=min(1.,a.per_beta_start+(1.-a.per_beta_start)*control_steps/a.per_beta_steps)
          batch=replay.sample(a.batch_size,dqn.device,beta=beta)
          loss,td_errors,indices=dqn.learn(batch)
          replay.update_priorities(indices,td_errors)
          losses.append(loss)
        done_ids=dones.nonzero(as_tuple=False).squeeze(-1)
        for lane in done_ids.tolist():
          if episodes_done>=a.episodes:
            break
          row={'episode':episodes_done+1,
               'episode_reward':float(episode_reward[lane]),
               'success':int(episode_success[lane]),
               'distance_to_target':float(info['distance'][lane]),
               'epsilon':eps,
               'per_beta':beta,
               'loss':float(np.mean(losses)) if losses else 0.}
          metrics.append(row); episodes_done+=1
          print(' '.join(f'{k}={v:.4f}' if isinstance(v,float) else f'{k}={v}' for k,v in row.items()),flush=True)
          episode_reward[lane]=0.; episode_success[lane]=False
          a.out.mkdir(parents=True,exist_ok=True)
          with (a.out/'metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row.keys()); writer.writeheader(); writer.writerows(metrics)
          if episodes_done%a.save_every==0 or episodes_done==a.episodes:
            dqn.save(a.out/f'dqn_episode_{episodes_done}.pt',config)
        if control_steps-last_log_step>=a.log_every_steps:
          mean_reward=float(episode_reward.mean())
          mean_distance=float(info['distance'].mean())
          current_loss=losses[-1] if losses else float('nan')
          print(f'[navigation] completed_episodes={episodes_done}/{a.episodes} envs={nav.n} control_steps={control_steps} mean_partial_reward={mean_reward:.3f} mean_distance={mean_distance:.3f} epsilon={eps:.3f} per_beta={beta:.3f} replay={len(replay)} loss={current_loss:.5f}',flush=True)
          last_log_step=control_steps
        obs=next_obs
    finally: wrapped.close()
if __name__=='__main__': main()
