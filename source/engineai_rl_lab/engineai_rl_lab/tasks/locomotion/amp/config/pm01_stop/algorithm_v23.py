"""Isolated state-curriculum change; all actor/PPO/AMP state retained."""
from pathlib import Path
import hashlib
import torch
from .algorithm_v22 import PM01FullLowSkillAMP
def state_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(state_equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(state_equal(x,y) for x,y in zip(a,b))
    return a==b

class PM01CaptureRSIAMP(PM01FullLowSkillAMP):
    def __init__(self,*args,capture_rsi_path,capture_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.capture_bank_sha=hashlib.sha256(Path(capture_rsi_path).read_bytes()).hexdigest()
        self.capture_parent_sha=hashlib.sha256(Path(capture_parent_checkpoint).read_bytes()).hexdigest()
        self.capture_parent=torch.load(capture_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'capture_bank_sha'):
            m.update(stopping_version='measured_arrival_state_curriculum_v23',
                capture_rsi_sha256=self.capture_bank_sha,capture_parent_sha256=self.capture_parent_sha,
                capture_curriculum='75percent_stop_resets_from_measured_late_stop_states;20s_episodes;full_history_restored;rewards_actor_std_LR_unchanged')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='full_low_skill_trust_baseline_v22':
            p=self.capture_parent
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],p[key]):raise ValueError('Capture curriculum requires selected complete model6200 state: '+key)
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v23] Measured late-stop reset curriculum only; original actor/critic/PPO/AMP/Adam/counters retained',flush=True)
        return super().load(state,load_cfg,strict)
