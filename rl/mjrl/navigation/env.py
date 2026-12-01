"""Goal navigation wrapper around the unchanged jumper.tripod PPO task."""
from __future__ import annotations
import math
import torch

# (forward m/s, lateral m/s, yaw rad/s). Commands stay within tripod's configured envelope.
ACTIONS=((0.,0.,0.),(.35,0.,0.),(-.25,0.,0.),(0.,0.,.55),(0.,0.,-.55),(.25,0.,.4),(.25,0.,-.4))

class NavigationEnv:
    def __init__(self, env, low_level_policy, action_repeat=25, goal_radius=.2, max_steps=400):
        self.env=env; self.raw=env.unwrapped; self.policy=low_level_policy; self.repeat=action_repeat
        self.goal_radius=goal_radius; self.max_steps=max_steps; self.device=env.device; self.n=env.num_envs
        self.robot=self.raw.scene["robot"]; self.goal=torch.zeros((self.n,2),device=self.device); self.steps=torch.zeros(self.n,device=self.device,dtype=torch.long)
        self.term=self.raw.command_manager.get_term("twist")
    def _obs(self):
        pos=self.robot.data.root_link_pos_w[:,:2]; yaw=self.robot.data.heading_w
        delta=self.goal-pos; dist=torch.linalg.vector_norm(delta,dim=1)
        bearing=torch.atan2(delta[:,1],delta[:,0]); rel=torch.atan2(torch.sin(bearing-yaw),torch.cos(bearing-yaw))
        return torch.cat((dist[:,None],rel[:,None],self.robot.data.root_link_lin_vel_b,self.robot.data.root_link_ang_vel_b),dim=1),dist,rel
    def reset(self):
        obs,_=self.env.reset(); origin=self.robot.data.root_link_pos_w[:,:2].clone()
        angle=torch.rand(self.n,device=self.device)*2*math.pi; radius=torch.empty(self.n,device=self.device).uniform_(1.5,3.0)
        self.goal=origin+torch.stack((radius*angle.cos(),radius*angle.sin()),dim=1); self.steps.zero_()
        return self._obs()[0]
    def step(self, action:int):
        command=torch.tensor(ACTIONS[action],device=self.device).expand(self.n,-1)
        rewards=torch.zeros(self.n,device=self.device); done=torch.zeros(self.n,dtype=torch.bool,device=self.device)
        obs,dist,rel=self._obs(); start=dist.clone(); used=0
        for _ in range(self.repeat):
            self.term.vel_command_b.copy_(command)
            actor_obs=self.raw.get_observations()
            with torch.no_grad(): joint=self.policy(actor_obs)
            _,_,dones,_=self.env.step(joint)
            done=dones.bool(); used+=1
            obs,dist,rel=self._obs()
            # Progress shaping is measured over the full macro action below.
            if done.any(): break
        self.steps+=1
        reached=dist<self.goal_radius
        fell=self.raw.termination_manager.get_term("fell_over") if "fell_over" in self.raw.termination_manager.active_terms else torch.zeros_like(done)
        rewards=2.0*(start-dist)+.1*torch.cos(rel)-.01*used+10.*reached.float()-5.*fell.float()
        done=done|reached|(self.steps>=self.max_steps)
        info={"distance":dist.detach(),"success":reached.detach(),"steps":used}
        return obs,rewards,done,info
