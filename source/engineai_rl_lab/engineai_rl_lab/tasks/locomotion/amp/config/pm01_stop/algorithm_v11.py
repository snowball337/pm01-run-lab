import torch
from tensordict import TensorDict
from .algorithm_v2 import PM01StopV2AMP
from .gated_model import skill_gate
"""Keep successful-stop replay and all state, restrict exploration to new skill."""
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v10 import PM01StopV10AMP
class PM01StopV11AMP(PM01StopV10AMP):
    def __init__(self,*args,stopping_capture_kl_coef=1.,**kwargs):
        super().__init__(*args,**kwargs);self.capture_kl_coef=float(stopping_capture_kl_coef)
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'capture_kl_coef'):
            m.update(stopping_version='successful_stop_reference_kl_v11',stopping_capture_regularization='sum_action_Gaussian_KL_mean_states_same_state_variance',stopping_capture_kl_coef=self.capture_kl_coef)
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
            expected={'stopping_version','stopping_fixed_learning_rate','stopping_capture_policy_sha256','stopping_capture_replay_sha256','stopping_capture_rehearsal_coef','stopping_bootstrap','stopping_braking_prefix_coef','stopping_low_walk_rehearsal_coef','stopping_rsi_recovery_coef','stopping_exploration_profile','stopping_capture_regularization','stopping_capture_kl_coef'}
            if changed!=expected:raise ValueError('Unreviewed exploration changes '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v11] Gaussian KL protects the measured successful stop function; full PPO/AMP state retained',flush=True)
        return super().load(state,load_cfg,strict)

    def policy_regularization_loss(self,obs):
        loss=PM01StopV2AMP.policy_regularization_loss(self,obs)
        ids=torch.randint(len(self._capture_x),(512,),device=self.device)
        x=self._capture_x[ids];target=self._capture_y[ids]
        mean=self.actor(TensorDict({'policy':x},batch_size=[len(ids)]))
        std=(self.actor.distribution.std_param[None,:]*skill_gate(x)).clamp_min(.001)
        kl=.5*((mean-target)/std).square().sum(1).mean()
        term=self.capture_kl_coef*kl;loss=term if loss is None else loss+term
        self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-target).square().mean().detach())
        self._last_standing_losses['stop_reference_kl']=float(kl.detach())
        return loss
