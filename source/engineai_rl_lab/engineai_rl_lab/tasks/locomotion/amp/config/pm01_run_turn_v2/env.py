"""Capture pre-reset terminal AMP state without modifying the Isaac Lab framework."""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from .observations import discriminator_frame,HISTORY_LENGTH


class PM01RunTurnV2Env(ManagerBasedRLEnv):
    def __init__(self,*args,**kwargs):
        self._amp_step_active=False
        self._amp_interval_command=None
        super().__init__(*args,**kwargs)

    def step(self,actions):
        self.extras.pop('terminal_obs',None)
        self._amp_interval_command=self.command_manager.get_command('base_velocity').clone()
        self._amp_step_active=True
        try:return super().step(actions)
        finally:self._amp_step_active=False

    def _reset_idx(self,env_ids):
        if self._amp_step_active and len(env_ids):
            # obs_buf is the prior control state's history; append the newly
            # measured terminal frame exactly once, before scene/sensors reset.
            old=self.obs_buf['disc']
            frame=discriminator_frame(self)
            terminal=torch.cat([old[:,1:],frame.unsqueeze(1)],dim=1)
            term=self.command_manager.get_term('base_velocity')
            valid=(term._metric_step_count+1>=HISTORY_LENGTH).float().unsqueeze(1)
            self.extras['terminal_obs']={'disc':terminal.detach(),
                'amp_command':self._amp_interval_command.detach().clone(),'amp_valid':valid}
        super()._reset_idx(env_ids)

    def reset(self,*args,**kwargs):
        self.extras.pop('terminal_obs',None)
        return super().reset(*args,**kwargs)
