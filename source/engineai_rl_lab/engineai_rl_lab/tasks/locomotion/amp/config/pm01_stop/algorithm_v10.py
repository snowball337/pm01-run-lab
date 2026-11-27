"""Keep successful-stop replay and all state, restrict exploration to new skill."""
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v9 import PM01StopV9AMP
class PM01StopV10AMP(PM01StopV9AMP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.branch_exploration=True
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'branch_exploration'):
            m.update(stopping_version='skill_only_exploration_v10',stopping_exploration_profile='std=clamp(base_std*existing_skill_gate,min0.001);deterministic_mean_and_ABI_unchanged')
        return m
    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='incoming_course_capture_v8':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Skill-exploration migration requires selected v8 candidate')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected skill-exploration source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected source AMP')
            current=self._checkpoint_metadata();changed={k for k in set(saved)|set(current) if saved.get(k)!=current.get(k)}
            expected={'stopping_version','stopping_fixed_learning_rate','stopping_capture_policy_sha256','stopping_capture_replay_sha256','stopping_capture_rehearsal_coef','stopping_bootstrap','stopping_braking_prefix_coef','stopping_low_walk_rehearsal_coef','stopping_rsi_recovery_coef','stopping_exploration_profile'}
            if changed!=expected:raise ValueError('Unreviewed exploration changes '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v10] Only new skill explores; deterministic policy, optimizer, critic and AMP retained',flush=True)
        return super().load(state,load_cfg,strict)
