"""Run a frozen PPO locomotion policy under a learned navigation DQN."""
from __future__ import annotations

import torch

from mjrl.navigation.dqn import DoubleDQN
from mjrl.navigation.env import ACTIONS, ACTION_NAMES
from mjrl.viewer.stats import Pacer


def load_dqn(checkpoint, device):
    """Load a DQN file, or the newest dqn_episode_*.pt in a directory."""
    from pathlib import Path

    path = Path(checkpoint).expanduser()
    if path.is_dir():
        choices = sorted(path.glob("dqn_episode_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
        if not choices:
            raise FileNotFoundError(f"no dqn_episode_*.pt checkpoint in {path}")
        path = choices[-1]
    if not path.is_file():
        raise FileNotFoundError(f"DQN checkpoint not found: {path}")
    agent = DoubleDQN(8, len(ACTIONS), device=device)
    checkpoint_config = agent.load(path)
    saved_actions = checkpoint_config.get("action_table")
    current_actions = [list(command) for command in ACTIONS]
    if saved_actions is not None and saved_actions != current_actions:
        raise ValueError(
            "DQN checkpoint action table does not match the current navigation "
            "action space; retrain with the current scripts/train_navigation.py"
        )
    if saved_actions is None:
        print("[navigation] checkpoint has no action-table metadata; assuming its "
              "action ordering matches the current navigation environment")
    agent.online.eval()
    agent.target.eval()
    for parameter in agent.online.parameters():
        parameter.requires_grad_(False)
    print(f"[navigation] DQN checkpoint {path.resolve()}")
    return agent


def _state(raw, target):
    robot = raw.scene["robot"]
    position = robot.data.root_link_pos_w[0, :2]
    heading = robot.data.heading_w[0]
    delta = target - position
    distance = torch.linalg.vector_norm(delta)
    bearing = torch.atan2(delta[1], delta[0])
    relative = torch.atan2(torch.sin(bearing - heading), torch.cos(bearing - heading))
    obs = torch.cat((distance.reshape(1), relative.reshape(1),
                     robot.data.root_link_lin_vel_b[0], robot.data.root_link_ang_vel_b[0]))
    return obs, position, distance, relative


def run_navigation(env, wrapped, ppo_policy, dqn, panel, viewer, max_steps, speed,
                   action_repeat=25, goal_radius=.2):
    """Run one interactive environment; max_steps counts PPO control steps."""
    raw = env.unwrapped
    if raw.num_envs != 1:
        raise ValueError("interactive target navigation requires exactly one environment")
    term = raw.command_manager.get_term("twist")
    device = env.device
    raw.reset()
    robot = raw.scene["robot"]
    target = robot.data.root_link_pos_w[0, :2].clone() + torch.tensor([1.5, 0.0], device=device)
    action_table = torch.tensor(ACTIONS, device=device, dtype=torch.float32)
    pacer = Pacer(raw.step_dt, speed)
    decisions = 0
    steps = 0
    if speed > 0:
        print(f"[navigation] running at {speed:g}x real time; target panel is ready")

    while viewer is None or viewer.is_running:
        if max_steps is not None and steps >= max_steps:
            print(f"\n[navigation] reached --steps {max_steps}; stopping")
            break
        requested = panel.consume_target()
        if requested is not None:
            target = torch.tensor(requested, device=device, dtype=torch.float32)
            print(f"\n[navigation] target set to x={requested[0]:.2f}, y={requested[1]:.2f}")

        obs, position, distance, relative = _state(raw, target)
        if float(distance) <= goal_radius:
            action_id = 0
            message = "Target reached — stopped"
        else:
            with torch.inference_mode():
                action_id = int(dqn.act(obs, epsilon=0.0)[0])
            message = "Navigating"
        command = action_table[action_id].unsqueeze(0)
        decisions += 1
        panel.update_state(x=float(position[0]), y=float(position[1]), distance=float(distance),
                           heading=float(relative), action=ACTION_NAMES[action_id], message=message)

        for _ in range(action_repeat):
            if viewer is not None and not viewer.is_running:
                break
            if max_steps is not None and steps >= max_steps:
                break
            # New browser targets take effect at the next high-level decision.
            pacer.wait()
            term.vel_command_b.copy_(command)
            with torch.inference_mode():
                obs_td = wrapped.get_observations()
                joint_action = ppo_policy(obs_td)
                _, _, dones, _ = wrapped.step(joint_action)
            steps += 1
            obs, position, distance, relative = _state(raw, target)
            fell = bool(dones[0])
            if float(distance) <= goal_radius or fell:
                if fell:
                    print("\n[navigation] robot terminated; resetting while keeping the selected target")
                    raw.reset(env_ids=torch.tensor([0], device=device, dtype=torch.long))
                break
        obs, position, distance, relative = _state(raw, target)
        message = "Target reached — stopped" if float(distance) <= goal_radius else "Navigating"
        panel.update_state(x=float(position[0]), y=float(position[1]), distance=float(distance),
                           heading=float(relative), action=ACTION_NAMES[action_id], message=message)
        if max_steps is not None and steps >= max_steps:
            print(f"\n[navigation] reached --steps {max_steps}; stopping")
            break
    else:
        print("\n[navigation] the live viewer was closed; stopping")
    print(f"[navigation] decisions={decisions}, PPO control steps={steps}")
    return steps
