"""Run -> gentle deceleration -> standing. No standing-to-running curriculum."""
import torch
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.command import PM01StandCommand, PM01StandCommandCfg


class PM01StopCommand(PM01StandCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if cfg.standing_fraction+cfg.stopping_fraction>1:raise ValueError('Invalid role fractions')
        index=torch.arange(self.num_envs,device=self.device)
        lo=round(self.num_envs*cfg.standing_fraction)
        hi=lo+round(self.num_envs*cfg.stopping_fraction)
        self.stop_profile_mask=(index>=lo)&(index<hi)
        self.stop_elapsed=torch.zeros(self.num_envs,device=self.device)
        self.stop_hold=torch.zeros_like(self.stop_elapsed)
        self.stop_deceleration=torch.zeros_like(self.stop_elapsed)
        self.stop_decelerating=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)

    def _set_stop_profile(self,env_ids=None,initial=False):
        if not hasattr(self,'stop_profile_mask'):return
        ids=self.stop_profile_mask.nonzero().flatten() if env_ids is None else torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        if env_ids is not None:ids=ids[self.stop_profile_mask[ids]]
        vx=(self.cfg.stop_initial_speed-(self.stop_elapsed[ids]-self.stop_hold[ids]).clamp_min(0)*self.stop_deceleration[ids]).clamp_min(0)
        self.target_command[ids]=0.
        self.target_command[ids,0]=vx
        self.stop_decelerating[ids]=(self.stop_elapsed[ids]>=self.stop_hold[ids])&(vx>0)
        if initial:self.vel_command_b[ids]=self.target_command[ids]

    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        self._set_stop_profile(env_ids,initial=False)

    def _update_command(self):
        self._set_stop_profile()
        super()._update_command()
        self.stop_elapsed+=self._env.step_dt
        self.is_standing_env[self.stop_profile_mask]=self.standing_mask[self.stop_profile_mask]

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        self.stop_elapsed[env_ids]=0.
        self.stop_hold[env_ids]=torch.empty(len(env_ids),device=self.device).uniform_(*self.cfg.stop_hold_s)
        self.stop_deceleration[env_ids]=torch.empty(len(env_ids),device=self.device).uniform_(*self.cfg.stop_deceleration_range)
        self.stop_decelerating[env_ids]=False
        result=super().reset(env_ids)
        self._set_stop_profile(env_ids,initial=True)
        return result


def locomotion_context(env):
    t=env.command_manager.get_term('base_velocity');ids=t.stand_joint_ids
    pose=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1).sqrt()
    return torch.stack([t.stop_profile_mask.float(),t.stop_decelerating.float(),t._stand_count*env.step_dt,pose],dim=1)


@configclass
class PM01StopCommandCfg(PM01StandCommandCfg):
    class_type=PM01StopCommand
    standing_fraction:float=.25
    stopping_fraction:float=.25
    stop_initial_speed:float=2.2
    stop_hold_s:tuple=(4.,7.)
    stop_deceleration_range:tuple=(.3,.5)
