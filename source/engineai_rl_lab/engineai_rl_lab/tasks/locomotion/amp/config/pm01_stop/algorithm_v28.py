"""Only change RSI objective-state restoration; preserve the selected v26 controller."""
from pathlib import Path
import hashlib,torch
from .algorithm_v26 import PM01DelayCaptureAMP
from .algorithm_v23 import state_equal


class PM01PhaseCaptureAMP(PM01DelayCaptureAMP):
    def __init__(self,*args,phase_capture_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.phase_capture_parent_sha=hashlib.sha256(Path(phase_capture_parent_checkpoint).read_bytes()).hexdigest()
        self.phase_capture_parent=torch.load(phase_capture_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'phase_capture_parent_sha'):
            m.update(stopping_version='objective_phase_coherent_capture_v28',phase_capture_parent_sha256=self.phase_capture_parent_sha,
                capture_objective_state='source_zero_speed_count_and_translated_source_anchor_restored;fresh_metric_sums_and_count_denominator',
                capture_phase_scope='same5936_source_physical_states_FIFO_lags_and_observations;objective_clock_and_anchor_only',
                phase_critic_context='v26_1132_critic_retained;v27_experiment_not_adopted')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='delay_coherent_capture_rsi_v26':
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],self.phase_capture_parent[key]):raise ValueError('Phase-state migration requires selected complete v26 source: '+key)
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v28] Identical actor/critic/Adam/AMP state; objective clock and translated anchor restored at training reset; original rewards and strict full-rollout acceptance retained',flush=True)
        return super().load(state,load_cfg,strict)
