"""Explicit dense terminal-speed objective migration; full state continuity."""
from pathlib import Path
import hashlib,torch
from .algorithm_v24 import PM01CaptureExplorationAMP
from .algorithm_v23 import state_equal

class PM01TerminalVelocityAMP(PM01CaptureExplorationAMP):
    def __init__(self,*args,terminal_velocity_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.terminal_velocity_parent_sha=hashlib.sha256(Path(terminal_velocity_parent_checkpoint).read_bytes()).hexdigest()
        self.terminal_velocity_parent=torch.load(terminal_velocity_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'terminal_velocity_parent_sha'):
            m.update(stopping_version='dense_terminal_forward_velocity_v25',terminal_velocity_parent_sha256=self.terminal_velocity_parent_sha,
                stopping_terminal_velocity_reward='extra_w-1_clip((actual_vx-command_vx)^2/0.05^2,100)*clamp(1-command_vx/0.4,0,1);post_hold_stop_profiles_only',
                stopping_objective_update='only_one_added_dense_terminal_velocity_penalty;old_rewards_and_actor_hyperparameters_retained;critic_continues_without_reset')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='capture_variance_floor_v24':
            p=self.terminal_velocity_parent
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],p[key]):raise ValueError('Terminal velocity objective requires selected full v24 state: '+key)
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v25] Explicit late-stop forward-velocity reward addition; actor/critic/PPO/Adam/AMP state and counters retained; reward curves across objectives are not directly comparable',flush=True)
        return super().load(state,load_cfg,strict)
