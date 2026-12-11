"""Batched goal-navigation wrapper around the unchanged jumper.tripod PPO task."""
from __future__ import annotations

import math

import torch

# (forward m/s, lateral m/s, yaw rad/s), within the tripod command envelope.
ACTIONS = (
    (0.0, 0.0, 0.0),       # Stop
    (0.25, 0.0, 0.0),      # Slow forward
    (0.5, 0.0, 0.0),       # Fast forward
    (0.0, 0.0, 0.5),       # Turn left
    (0.0, 0.0, -0.5),      # Turn right
    (0.25, 0.0, 0.25),     # Forward + left
    (0.25, 0.0, -0.25),    # Forward + right
)
ACTION_NAMES = (
    "Stop",
    "Slow forward",
    "Fast forward",
    "Turn left",
    "Turn right",
    "Forward + left",
    "Forward + right",
)


class NavigationEnv:
    """Vectorized macro-step environment; each lane has its own target and action."""

    def __init__(
        self, env, low_level_policy, action_repeat=25, goal_radius=0.2, max_steps=400,
        reward_progress_coef=1.0, reward_heading_coef=0.3,
        reward_time_coef=0.001, reward_goal_bonus=5.0, reward_fall_penalty=5.0,
    ):
        self.env = env
        self.raw = env.unwrapped
        self.policy = low_level_policy
        self.repeat = action_repeat
        self.goal_radius = goal_radius
        self.max_steps = max_steps
        self.reward_progress_coef = reward_progress_coef
        self.reward_heading_coef = reward_heading_coef
        self.reward_time_coef = reward_time_coef
        self.reward_goal_bonus = reward_goal_bonus
        self.reward_fall_penalty = reward_fall_penalty
        self.device = env.device
        self.n = env.num_envs
        self.robot = self.raw.scene["robot"]
        self.goal = torch.zeros((self.n, 2), device=self.device)
        self.steps = torch.zeros(self.n, device=self.device, dtype=torch.long)
        self.term = self.raw.command_manager.get_term("twist")
        self.action_table = torch.tensor(ACTIONS, dtype=torch.float32, device=self.device)

    def _observation(self):
        position = self.robot.data.root_link_pos_w[:, :2]
        heading = self.robot.data.heading_w
        delta = self.goal - position
        distance = torch.linalg.vector_norm(delta, dim=1)
        bearing = torch.atan2(delta[:, 1], delta[:, 0])
        relative_heading = torch.atan2(torch.sin(bearing - heading), torch.cos(bearing - heading))
        observation = torch.cat(
            (
                distance[:, None],
                relative_heading[:, None],
                self.robot.data.root_link_lin_vel_b,
                self.robot.data.root_link_ang_vel_b,
            ),
            dim=1,
        )
        return observation, distance, relative_heading

    def _new_goals(self, env_ids):
        if env_ids.numel() == 0:
            return
        origin = self.robot.data.root_link_pos_w[env_ids, :2].clone()
        angle = torch.rand(len(env_ids), device=self.device) * (2.0 * math.pi)
        radius = torch.empty(len(env_ids), device=self.device).uniform_(1.5, 3.0)
        self.goal[env_ids] = origin + torch.stack(
            (radius * angle.cos(), radius * angle.sin()), dim=1
        )

    def reset(self):
        self.env.reset()
        self.steps.zero_()
        self._new_goals(torch.arange(self.n, device=self.device))
        return self._observation()[0]

    def step(self, actions: torch.Tensor):
        actions = actions.to(device=self.device, dtype=torch.long).reshape(self.n)
        command = self.action_table[actions]
        observation, distance, relative_heading = self._observation()
        start_distance = distance.clone()
        sim_done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        used = 0

        # Stop the shared macro-step if any lane terminates or reaches its goal.
        # This keeps terminal states available before explicitly resetting those lanes.
        for _ in range(self.repeat):
            self.term.vel_command_b.copy_(command)
            with torch.no_grad():
                joint_action = self.policy(self.raw.get_observations())
            _, _, dones, _ = self.env.step(joint_action)
            sim_done = dones.bool()
            used += 1
            observation, distance, relative_heading = self._observation()
            if sim_done.any() or (distance < self.goal_radius).any():
                break

        self.steps += 1
        reached = distance < self.goal_radius
        fell = (
            self.raw.termination_manager.get_term("fell_over").bool()
            if "fell_over" in self.raw.termination_manager.active_terms
            else torch.zeros_like(sim_done)
        )
        timeout = self.steps >= self.max_steps
        done = sim_done | reached | timeout
        reward = (
            self.reward_progress_coef * (start_distance - distance)
            + self.reward_heading_coef * torch.cos(relative_heading)
            - self.reward_time_coef * used
            + self.reward_goal_bonus * reached.float()
            - self.reward_fall_penalty * fell.float()
        )

        # Explicit partial resets preserve each lane's terminal state/reward and
        # prevent the simulator's vector auto-reset from mixing goals across lanes.
        env_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if env_ids.numel():
            self.raw.reset(env_ids=env_ids)
            self.steps[env_ids] = 0
            self._new_goals(env_ids)
            observation = self.raw.get_observations()["actor"]
            # Navigation observations are built from state, not the PPO actor set.
            observation = self._observation()[0]

        info = {
            "distance": distance.detach(),
            "success": reached.detach(),
            "fell": fell.detach(),
            "steps": used,
        }
        return observation, reward, done, info
