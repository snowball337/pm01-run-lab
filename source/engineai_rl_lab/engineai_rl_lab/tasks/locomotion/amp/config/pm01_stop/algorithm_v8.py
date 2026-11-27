"""Audited objective/exploration migration, with no optimizer or AMP reset."""
from pathlib import Path
import hashlib,torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v6 import PM01StopV6AMP

class PM01StopV8AMP(PM01StopV6AMP):
    def __init__(self,*args,stopping_v6_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        p=Path(stopping_v6_checkpoint);self.capture_parent_sha=hashlib.sha256(p.read_bytes()).hexdigest()
        self._capture_parent=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'capture_parent_sha'):
            m.update(stopping_version='incoming_course_capture_v8',stopping_v6_parent_sha256=self.capture_parent_sha,
                stopping_fixed_learning_rate=1.e-5,stopping_capture_reward='incoming_1s_course_lateral_scale0.05_w-0.5_heading_change_scale0.1_w-0.5_zero_pose_scale0.08_w-1_v8')
        return m
    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='frozen_qualified_backbone_skill_v6':
            p=self._capture_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Capture migration requires selected full-course v6 checkpoint')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected capture source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected capture source AMP')
            current=self._checkpoint_metadata();changed={k for k in set(saved)|set(current) if saved.get(k)!=current.get(k)}
            if changed!={'stopping_version','stopping_exploration_std_max','stopping_capture_reward','stopping_v6_parent_sha256','stopping_fixed_learning_rate'}:raise ValueError('Unreviewed capture objective changes '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v8] Explicit scaled capture objective and std cap 0.05; actor mean, critic, AMP, replay and Adam moments retained',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            self.learning_rate=1.e-5
            for group in self.optimizer.param_groups:group['lr']=self.learning_rate
        return result
