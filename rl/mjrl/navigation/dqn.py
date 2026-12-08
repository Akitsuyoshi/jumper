"""Double-DQN components for hierarchical Jumper navigation."""
from __future__ import annotations
import random
import sys
import types
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn

class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(256, 256)):
        super().__init__(); layers=[]; width=obs_dim
        for size in hidden:
            layers.extend((nn.Linear(width,size),nn.ReLU())); width=size
        layers.append(nn.Linear(width,n_actions)); self.net=nn.Sequential(*layers)
    def forward(self, obs): return self.net(obs)

@dataclass
class Transition:
    obs: torch.Tensor
    action: int
    reward: float
    next_obs: torch.Tensor
    done: bool
    discount: float

class ReplayBuffer:
    def __init__(self, capacity): self.items=deque(maxlen=capacity)
    def add(self,*args): self.items.append(Transition(*args))
    def sample(self,size,device):
        b=random.sample(self.items,size)
        return (torch.stack([x.obs for x in b]).to(device),torch.tensor([x.action for x in b],device=device),
          torch.tensor([x.reward for x in b],dtype=torch.float32,device=device),torch.stack([x.next_obs for x in b]).to(device),
          torch.tensor([x.done for x in b],dtype=torch.float32,device=device),torch.tensor([x.discount for x in b],dtype=torch.float32,device=device))
    def __len__(self): return len(self.items)

class DoubleDQN:
    def __init__(self,obs_dim,n_actions,device="cpu",lr=3e-4,gamma=.99,target_update=1000):
        self.device=torch.device(device); self.online=QNetwork(obs_dim,n_actions).to(self.device)
        self.target=QNetwork(obs_dim,n_actions).to(self.device); self.target.load_state_dict(self.online.state_dict()); self.target.eval()
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=lr); self.gamma=gamma; self.target_update=target_update; self.updates=0
    def act(self, obs, epsilon):
        """Choose independent epsilon-greedy actions for a batch of lanes."""
        obs = obs.to(self.device)
        if obs.ndim == 1:
            obs = obs.unsqueeze(0)
        with torch.no_grad():
            actions = self.online(obs).argmax(dim=1)
        explore = torch.rand(len(obs), device=self.device) < epsilon
        random_actions = torch.randint(
            self.online.net[-1].out_features, (len(obs),), device=self.device
        )
        return torch.where(explore, random_actions, actions)

    def learn(self,batch):
        obs,actions,rewards,next_obs,dones,discounts=batch; q=self.online(obs).gather(1,actions[:,None]).squeeze(1)
        with torch.no_grad():
            best=self.online(next_obs).argmax(1); nq=self.target(next_obs).gather(1,best[:,None]).squeeze(1); target=rewards+(1-dones)*discounts*nq
        loss=nn.functional.smooth_l1_loss(q,target); self.optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(),10.); self.optimizer.step(); self.updates+=1
        if self.updates%self.target_update==0: self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())
    def save(self,path:Path,config:dict):
        def plain(value):
            if isinstance(value, Path):
                return str(value)
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(plain(item) for item in value)
            return value

        path.parent.mkdir(parents=True,exist_ok=True); torch.save({"online":self.online.state_dict(),"target":self.target.state_dict(),"optimizer":self.optimizer.state_dict(),"updates":self.updates,"config":plain(config)},path)
    def load(self,path:Path):
        # Python 3.13 pickles pathlib objects as pathlib._local.PosixPath. That
        # internal module does not exist in Python 3.12, which is common on local
        # training machines. Older training checkpoints include Path values in
        # their saved CLI config, so alias those class names while unpickling.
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
            state=torch.load(path,map_location=self.device,weights_only=False)
        finally:
            if added_alias:
                sys.modules.pop(alias_name, None)
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state.get("target",state["online"])); self.optimizer.load_state_dict(state["optimizer"]); self.updates=state.get("updates",0)
        return state.get("config",{})
