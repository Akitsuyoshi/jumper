"""Double-DQN networks and prioritized replay for Jumper navigation."""
from __future__ import annotations

import random
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """Legacy DQN architecture retained to load existing checkpoints."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256)):
        super().__init__()
        layers = []
        width = obs_dim
        for size in hidden:
            layers.extend((nn.Linear(width, size), nn.ReLU()))
            width = size
        layers.append(nn.Linear(width, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, obs):
        return self.net(obs)


class DuelingQNetwork(nn.Module):
    """Shared feature extractor with separate value and action-advantage heads."""

    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256)):
        super().__init__()
        layers = []
        width = obs_dim
        for size in hidden:
            layers.extend((nn.Linear(width, size), nn.ReLU()))
            width = size
        self.features = nn.Sequential(*layers)
        self.value = nn.Linear(width, 1)
        self.advantage = nn.Linear(width, n_actions)

    def forward(self, obs):
        features = self.features(obs)
        value = self.value(features)
        advantage = self.advantage(features)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


@dataclass
class Transition:
    obs: torch.Tensor
    action: int
    reward: float
    next_obs: torch.Tensor
    done: bool
    discount: float


class ReplayBuffer:
    """Proportional prioritized replay using a binary sum tree."""

    def __init__(self, capacity: int, alpha: float = 0.6, priority_epsilon: float = 1e-5):
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        if alpha < 0:
            raise ValueError("PER alpha must be nonnegative")
        if priority_epsilon <= 0:
            raise ValueError("PER priority epsilon must be positive")
        self.capacity = int(capacity)
        self.tree_capacity = 1 << (self.capacity - 1).bit_length()
        self.alpha = float(alpha)
        self.priority_epsilon = float(priority_epsilon)
        self.items: list[Transition | None] = [None] * self.capacity
        self.tree = np.zeros(2 * self.tree_capacity, dtype=np.float64)
        self.position = 0
        self.size = 0
        self.max_priority = 1.0

    def _set_priority(self, index: int, priority: float) -> None:
        tree_index = index + self.tree_capacity
        change = priority - self.tree[tree_index]
        while tree_index:
            self.tree[tree_index] += change
            tree_index //= 2

    def add(self, *args) -> None:
        self.items[self.position] = Transition(*args)
        self._set_priority(self.position, self.max_priority ** self.alpha)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _find_prefix_sum(self, value: float) -> int:
        node = 1
        while node < self.tree_capacity:
            left = node * 2
            if value < self.tree[left]:
                node = left
            else:
                value -= self.tree[left]
                node = left + 1
        return min(node - self.tree_capacity, self.capacity - 1)

    def sample(self, size: int, device, beta: float = 0.4):
        if size < 1 or size > self.size:
            raise ValueError(f"cannot sample {size} transitions from replay size {self.size}")
        if not 0 <= beta <= 1:
            raise ValueError("PER beta must be in [0, 1]")
        total = float(self.tree[1])
        if not np.isfinite(total) or total <= 0:
            raise RuntimeError("replay priority sum is not positive and finite")

        segment = total / size
        indices = np.empty(size, dtype=np.int64)
        probabilities = np.empty(size, dtype=np.float64)
        batch: list[Transition] = []
        for slot in range(size):
            value = random.uniform(segment * slot, segment * (slot + 1))
            index = self._find_prefix_sum(min(value, np.nextafter(total, 0)))
            transition = self.items[index]
            if transition is None:
                raise RuntimeError("sum tree selected an empty replay slot")
            indices[slot] = index
            probabilities[slot] = self.tree[index + self.tree_capacity] / total
            batch.append(transition)

        weights = np.power(self.size * probabilities, -beta)
        weights /= weights.max()
        tensors = (
            torch.stack([item.obs for item in batch]).to(device),
            torch.tensor([item.action for item in batch], dtype=torch.long, device=device),
            torch.tensor([item.reward for item in batch], dtype=torch.float32, device=device),
            torch.stack([item.next_obs for item in batch]).to(device),
            torch.tensor([item.done for item in batch], dtype=torch.float32, device=device),
            torch.tensor([item.discount for item in batch], dtype=torch.float32, device=device),
            torch.tensor(weights, dtype=torch.float32, device=device),
            indices,
        )
        return tensors

    def update_priorities(self, indices, td_errors) -> None:
        errors = torch.as_tensor(td_errors).detach().abs().cpu().numpy().reshape(-1)
        if len(indices) != len(errors):
            raise ValueError("priority indices and TD errors must have matching lengths")
        for index, error in zip(indices, errors):
            priority = float(error) + self.priority_epsilon
            if not np.isfinite(priority):
                continue
            self.max_priority = max(self.max_priority, priority)
            self._set_priority(int(index), priority ** self.alpha)

    def __len__(self):
        return self.size


class DoubleDQN:
    def __init__(self, obs_dim, n_actions, device="cpu", lr=3e-4, gamma=.99,
                 target_update=1000, dueling=True):
        self.device = torch.device(device)
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.dueling = bool(dueling)
        network = DuelingQNetwork if self.dueling else QNetwork
        self.online = network(self.obs_dim, self.n_actions).to(self.device)
        self.target = network(self.obs_dim, self.n_actions).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.gamma = gamma
        self.target_update = target_update
        self.updates = 0

    def act(self, obs, epsilon):
        """Choose independent epsilon-greedy actions for a batch of lanes."""
        obs = obs.to(self.device)
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        with torch.no_grad():
            actions = self.online(obs).argmax(dim=1)
        explore = torch.rand(len(obs), device=self.device) < epsilon
        random_actions = torch.randint(self.n_actions, (len(obs),), device=self.device)
        return torch.where(explore, random_actions, actions)

    def learn(self, batch):
        (obs, actions, rewards, next_obs, dones, discounts,
         importance_weights, indices) = batch
        q_values = self.online(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            # Double DQN: online chooses the next action; target evaluates it.
            next_actions = self.online(next_obs).argmax(dim=1)
            next_values = self.target(next_obs).gather(1, next_actions[:, None]).squeeze(1)
            targets = rewards + (1.0 - dones) * discounts * next_values
        td_errors = targets - q_values
        per_item_loss = nn.functional.smooth_l1_loss(q_values, targets, reduction="none")
        loss = (importance_weights * per_item_loss).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item()), td_errors.detach(), indices

    def save(self, path: Path, config: dict):
        def plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(plain(item) for item in value)
            return value

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
            "architecture": "dueling" if self.dueling else "legacy",
            "config": plain(config),
        }, path)

    def load(self, path: Path):
        # Python 3.13 pickles pathlib objects as pathlib._local.PosixPath. Alias
        # that private module while loading checkpoints on Python 3.12.
        alias_name = "pathlib._local"
        added_alias = alias_name not in sys.modules
        if added_alias:
            import pathlib

            alias = types.ModuleType(alias_name)
            alias.__package__ = "pathlib"
            for name in ("Path", "PosixPath", "WindowsPath", "PurePath",
                         "PurePosixPath", "PureWindowsPath"):
                if hasattr(pathlib, name):
                    setattr(alias, name, getattr(pathlib, name))
            sys.modules[alias_name] = alias
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
        finally:
            if added_alias:
                sys.modules.pop(alias_name, None)

        requested_dueling = self.dueling
        architecture = state.get("architecture")
        if architecture is None:
            architecture = "legacy" if any(key.startswith("net.") for key in state["online"]) else "dueling"
        legacy_weights = architecture != "dueling"
        migrate_legacy = legacy_weights and requested_dueling
        self.dueling = not legacy_weights or migrate_legacy
        if migrate_legacy:
            # Preserve the old Q function exactly: make V the mean old Q value
            # and A the old Q vector, so V + A - mean(A) equals old Q.
            self.online = DuelingQNetwork(self.obs_dim, self.n_actions).to(self.device)
            self.target = DuelingQNetwork(self.obs_dim, self.n_actions).to(self.device)
            legacy_target = state.get("target", state["online"])
            self._copy_legacy_to_dueling(state["online"], self.online)
            self._copy_legacy_to_dueling(legacy_target, self.target)
            print("[navigation] migrated legacy DQN weights to dueling heads; optimizer reset")
        else:
            network = DuelingQNetwork if self.dueling else QNetwork
            self.online = network(self.obs_dim, self.n_actions).to(self.device)
            self.target = network(self.obs_dim, self.n_actions).to(self.device)
            self.online.load_state_dict(state["online"])
            self.target.load_state_dict(state.get("target", state["online"]))
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        if "optimizer" in state and not migrate_legacy:
            try:
                self.optimizer.load_state_dict(state["optimizer"])
            except (ValueError, KeyError):
                # An older checkpoint may carry optimizer state for a different
                # architecture. Network weights remain usable; optimizer starts fresh.
                pass
        self.updates = state.get("updates", 0)
        return state.get("config", {})

    @staticmethod
    def _copy_legacy_to_dueling(source, destination):
        with torch.no_grad():
            destination.features[0].weight.copy_(source["net.0.weight"])
            destination.features[0].bias.copy_(source["net.0.bias"])
            destination.features[2].weight.copy_(source["net.2.weight"])
            destination.features[2].bias.copy_(source["net.2.bias"])
            output_weight = source["net.4.weight"]
            output_bias = source["net.4.bias"]
            destination.advantage.weight.copy_(output_weight)
            destination.advantage.bias.copy_(output_bias)
            destination.value.weight.copy_(output_weight.mean(dim=0, keepdim=True))
            destination.value.bias.copy_(output_bias.mean().reshape(1))
