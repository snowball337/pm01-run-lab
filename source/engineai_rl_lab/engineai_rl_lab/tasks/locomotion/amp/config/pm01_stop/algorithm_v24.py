"""Explicit variance-floor migration; deterministic means and full state preserved."""
from pathlib import Path
import hashlib,torch
from .algorithm_v23 import PM01CaptureRSIAMP,state_equal

class PM01CaptureExplorationAMP(PM01CaptureRSIAMP):
    def __init__(self,*args,capture_exploration_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.capture_exploration_parent_sha=hashlib.sha256(Path(capture_exploration_parent_checkpoint).read_bytes()).hexdigest()
        self.capture_exploration_parent=torch.load(capture_exploration_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'capture_exploration_parent_sha'):
            m.update(stopping_version='capture_variance_floor_v24',capture_exploration_parent_sha256=self.capture_exploration_parent_sha,
                stopping_exploration_profile='std=max(raw_std*balance_gate,0.001+0.004*low_speed_gate);run>=2.05mps_exact0.001;quiet_low0.005',
                capture_trust_and_reference_variance='same actual policy std in stochastic sampling, logprob, trust guard and reference KL;original numeric KL budgets retained')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='measured_arrival_state_curriculum_v23':
            p=self.capture_exploration_parent
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],p[key]):raise ValueError('Variance migration requires selected full v23 checkpoint: '+key)
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v24] Initial deterministic actor and all PPO/Adam/AMP state retained; explicit smooth low-speed variance floor0.005; run variance unchanged',flush=True)
        return super().load(state,load_cfg,strict)
