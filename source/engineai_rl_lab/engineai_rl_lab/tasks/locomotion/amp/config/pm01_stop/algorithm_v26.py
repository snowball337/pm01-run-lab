"""Explicit coherent-reset curriculum migration; original v24 objective retained."""
from pathlib import Path
import hashlib,torch
from .algorithm_v24 import PM01CaptureExplorationAMP
from .algorithm_v23 import state_equal

class PM01DelayCaptureAMP(PM01CaptureExplorationAMP):
    def __init__(self,*args,delay_capture_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.delay_capture_parent_sha=hashlib.sha256(Path(delay_capture_parent_checkpoint).read_bytes()).hexdigest()
        self.delay_capture_parent=torch.load(delay_capture_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'delay_capture_parent_sha'):
            m.update(stopping_version='delay_coherent_capture_rsi_v26',delay_capture_parent_sha256=self.delay_capture_parent_sha,
                capture_actuator_state='format2_real_position_velocity_effort_FIFO_and_actual_time_lags_restored_after_reset_forward',
                capture_reset_scope='physical_root_joints_actor_critic_history_and_actuator_FIFO_lags;PhysX_contact_solver_warmstart_not_claimed_reproduced',
                stopping_objective_update='same_v24_rewards_and_hyperparameters;v25_dense_velocity_penalty_not_adopted')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='capture_variance_floor_v24':
            p=self.delay_capture_parent
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],p[key]):raise ValueError('Coherent reset curriculum requires selected full v24 state: '+key)
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v26] Complete selected v24 PPO/Adam/AMP state retained; measured FIFO/lag restored in reset curriculum; no v25 reward addition',flush=True)
        return super().load(state,load_cfg,strict)
