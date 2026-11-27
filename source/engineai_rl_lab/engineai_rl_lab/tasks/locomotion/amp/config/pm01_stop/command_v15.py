"""Constant maximum deceleration followed by a quadratic, zero-acceleration tail."""
import torch
from .command_v13 import PM01PersistentCaptureCommand
class PM01SmoothStopCommand(PM01PersistentCaptureCommand):
    @property
    def heading_error(self):
        value=super().heading_error
        gain=float(getattr(self.cfg,'stop_heading_observation_gain',1.))
        if gain==1. or not hasattr(self,'_stop_reference_ready'):return value
        blend=((2.05-self.command[:,0].clamp_min(0.))/.25).clamp(0,1)
        corrected=value*(1+(gain-1)*blend)
        return torch.where(self.stop_profile_mask&self._stop_reference_ready,corrected,value)
    def _set_stop_profile(self,env_ids=None,initial=False):
        if not hasattr(self,'stop_profile_mask'):return
        ids=self.stop_profile_mask.nonzero().flatten() if env_ids is None else torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        if env_ids is not None:ids=ids[self.stop_profile_mask[ids]]
        initial_speed=self.cfg.stop_initial_speed;tail=min(initial_speed,float(getattr(self.cfg,'stop_tail_speed',.6)))
        elapsed=(self.stop_elapsed[ids]-self.stop_hold[ids]).clamp_min(0);rate=self.stop_deceleration[ids]
        switch=(initial_speed-tail)/rate;duration=2*tail/rate
        linear=(initial_speed-rate*elapsed).clamp_min(0)
        smooth=tail*(1-(elapsed-switch).clamp_min(0)/duration).clamp_min(0).square()
        vx=torch.where(elapsed<=switch,linear,smooth)
        self.target_command[ids]=0.;self.target_command[ids,0]=vx
        self.stop_decelerating[ids]=(self.stop_elapsed[ids]>=self.stop_hold[ids])&(vx>0)
        if initial:self.vel_command_b[ids]=self.target_command[ids]

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        result=super().reset(env_ids)
        choices=getattr(self.cfg,'stop_deceleration_choices',None)
        if choices:
            ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long);ids=ids[self.stop_profile_mask[ids]]
            lo,hi=self.cfg.stop_deceleration_range
            u=(self.stop_deceleration[ids]-lo)/max(hi-lo,1.e-8)
            index=(u*len(choices)).long().clamp(0,len(choices)-1)
            self.stop_deceleration[ids]=self.stop_deceleration.new_tensor(choices)[index]
            self._set_stop_profile(ids,initial=True)
        return result
