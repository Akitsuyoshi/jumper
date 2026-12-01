#!/usr/bin/env python3
"""Train Double DQN navigation over a frozen jumper.tripod PPO policy."""
from __future__ import annotations
import argparse, csv, random
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from mjrl.backend.resolve import resolve
from mjrl.backend.select import use_backend
from mjrl.navigation.dqn import DoubleDQN, ReplayBuffer
from mjrl.navigation.env import NavigationEnv
import tasks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo-checkpoint',required=True,type=Path); p.add_argument('--resume',type=Path); p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--num-envs',type=int,default=1); p.add_argument('--action-repeat',type=int,default=25)
    p.add_argument('--batch-size',type=int,default=128); p.add_argument('--replay-size',type=int,default=100000)
    p.add_argument('--warmup',type=int,default=1000); p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--epsilon-start',type=float,default=1.)
    p.add_argument('--epsilon-end',type=float,default=.05); p.add_argument('--epsilon-decay-steps',type=int,default=50000)
    p.add_argument('--max-steps',type=int,default=400); p.add_argument('--save-every',type=int,default=25)
    p.add_argument('--out',type=Path,default=Path('logs/navigation')); p.add_argument('--seed',type=int,default=1)
    a=p.parse_args()
    if a.num_envs != 1:
        p.error('--num-envs currently must be 1: the navigation collector is single-environment; larger batches would discard transitions')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    res=resolve('auto','auto',a.num_envs,training=True); use_backend(res)
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.rl.runner import MjlabOnPolicyRunner
    cfg=tasks.load_env_cfg('jumper.tripod',play=True); cfg.scene.num_envs=a.num_envs; cfg.episode_length_s=1e9
    agent=tasks.load_agent_cfg('jumper.tripod'); env=ManagerBasedRlEnv(cfg=cfg,device=res.device)
    wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner_cls=tasks.load_runner_cls('jumper.tripod') or MjlabOnPolicyRunner
    runner=runner_cls(wrapped,asdict(agent),device=res.device)
    runner.load(str(a.ppo_checkpoint),load_cfg={'actor':True},strict=True,map_location=res.device)
    policy=runner.get_inference_policy(device=res.device); policy.eval()
    for param in runner.alg.actor.parameters(): param.requires_grad_(False)
    nav=NavigationEnv(wrapped,policy,a.action_repeat,max_steps=a.max_steps)
    dqn=DoubleDQN(8,7,device=res.device,lr=a.lr,gamma=a.gamma); replay=ReplayBuffer(a.replay_size)
    if a.resume: dqn.load(a.resume)
    config=vars(a).copy(); config['ppo_checkpoint']=str(a.ppo_checkpoint); metrics=[]; step=0
    try:
      for ep in range(1,a.episodes+1):
        obs=nav.reset()[0]; total=0.; dists=[]; won=[]; losses=[]; done=False
        while not done:
          eps=max(a.epsilon_end,a.epsilon_start-(a.epsilon_start-a.epsilon_end)*step/a.epsilon_decay_steps)
          act=dqn.act(obs,eps); nxt,reward,dones,info=nav.step(act); done=bool(dones[0])
          replay.add(obs.cpu(),act,float(reward[0]),nxt[0].cpu(),done,dqn.gamma**info['steps'])
          obs=nxt[0]; total+=float(reward[0]); dists.append(float(info['distance'][0])); won.append(bool(info['success'][0])); step+=info['steps']
          if len(replay)>=max(a.warmup,a.batch_size): losses.append(dqn.learn(replay.sample(a.batch_size,dqn.device)))
        row={'episode':ep,'episode_reward':total,'success':int(any(won)),'distance_to_target':dists[-1],'epsilon':eps,'loss':float(np.mean(losses)) if losses else 0.}
        metrics.append(row); print(' '.join(f'{k}={v:.4f}' if isinstance(v,float) else f'{k}={v}' for k,v in row.items()))
        a.out.mkdir(parents=True,exist_ok=True)
        with (a.out/'metrics.csv').open('w',newline='') as f:
          writer=csv.DictWriter(f,fieldnames=row.keys()); writer.writeheader(); writer.writerows(metrics)
        if ep%a.save_every==0 or ep==a.episodes: dqn.save(a.out/f'dqn_episode_{ep}.pt',config)
    finally: wrapped.close()
if __name__=='__main__': main()
