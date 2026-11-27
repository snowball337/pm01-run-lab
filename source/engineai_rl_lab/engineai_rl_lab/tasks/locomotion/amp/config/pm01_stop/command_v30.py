"""Pure terminal-foot metrics; preserve the existing objective clock and commands."""
import torch
from .command_v28 import PM01PhaseCoherentStopCommand
from .rewards_v30 import terminal_stagger_state

METRICS=(
    'stop_terminal_feet_stagger_signed_mean',
    'stop_terminal_feet_stagger_abs_mean',
    'stop_terminal_feet_stagger_abs_max',
    'stop_terminal_feet_stagger_excess_mean',
    'stop_terminal_feet_stagger_excess_max',
    'stop_terminal_feet_stagger_violation_fraction',
    'stop_terminal_feet_stagger_right_excess_fraction',
    'stop_terminal_feet_stagger_left_excess_fraction',
    'stop_zero_feet_stagger_abs_mean',
    'stop_zero_feet_stagger_abs_max',
)

class PM01TerminalStaggerStopCommand(PM01PhaseCoherentStopCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        names=[self.robot.body_names[i] for i in self._robot_foot_body_ids]
        if names!=['LINK_ANKLE_ROLL_L','LINK_ANKLE_ROLL_R']:
            raise ValueError('Terminal stagger needs explicit left/right foot order: '+str(names))
        self._terminal_stagger_count=torch.zeros(self.num_envs,device=self.device)
        self._terminal_stagger_zero_count=torch.zeros_like(self._terminal_stagger_count)
        self._terminal_stagger_sums={name:torch.zeros_like(self._terminal_stagger_count) for name in METRICS}
        for name in METRICS:self.metrics[name]=torch.zeros_like(self._terminal_stagger_count)

    def _update_metrics(self):
        super()._update_metrics()
        if not hasattr(self,'_terminal_stagger_count'):return
        signed,_,phase,allowance,excess=terminal_stagger_state(self._env)
        active=phase>0;zero=active&(self.command[:,0]<=1.e-4)
        self._terminal_stagger_count+=active
        self._terminal_stagger_zero_count+=zero
        values={
            'stop_terminal_feet_stagger_signed_mean':signed,
            'stop_terminal_feet_stagger_abs_mean':signed.abs(),
            'stop_terminal_feet_stagger_excess_mean':excess,
            'stop_terminal_feet_stagger_violation_fraction':(excess>0).float(),
            'stop_terminal_feet_stagger_right_excess_fraction':(signed>allowance).float(),
            'stop_terminal_feet_stagger_left_excess_fraction':(signed<-allowance).float(),
            'stop_zero_feet_stagger_abs_mean':signed.abs(),
        }
        for name,value in values.items():
            is_zero=name.startswith('stop_zero_')
            self._terminal_stagger_sums[name]+=value*(zero if is_zero else active)
            count=self._terminal_stagger_zero_count if is_zero else self._terminal_stagger_count
            self.metrics[name]=self._terminal_stagger_sums[name]/count.clamp_min(1.)
        for name,value,mask in [
            ('stop_terminal_feet_stagger_abs_max',signed.abs(),active),
            ('stop_terminal_feet_stagger_excess_max',excess,active),
            ('stop_zero_feet_stagger_abs_max',signed.abs(),zero)]:
            self._terminal_stagger_sums[name]=torch.maximum(self._terminal_stagger_sums[name],value*mask)
            self.metrics[name]=self._terminal_stagger_sums[name].clone()

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        result=super().reset(env_ids)
        if hasattr(self,'_terminal_stagger_count'):
            self._terminal_stagger_count[env_ids]=0.
            self._terminal_stagger_zero_count[env_ids]=0.
            for name in METRICS:
                self._terminal_stagger_sums[name][env_ids]=0.
                self.metrics[name][env_ids]=0.
        return result
