"""Learn dynamic stand capture while rehearsing qualified static balance and gait."""
from pathlib import Path
import hashlib,torch
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v11 import PM01StopV11AMP
from .algorithm_v2 import PM01StopV2AMP
from .gated_model_v14 import balance_gate
class PM01StopV14AMP(PM01StopV11AMP):
    def __init__(self,*args,stopping_static_replay,stopping_static_kl_coef=1.,**kwargs):
        super().__init__(*args,**kwargs)
        p=Path(stopping_static_replay);self.static_sha=hashlib.sha256(p.read_bytes()).hexdigest()
        d=torch.load(p,map_location='cpu',mmap=True,weights_only=False);keep=d['standing']&~d['heldout']
        self._static_x=d['policy_observations'][keep].to(self.device)
        with torch.no_grad():self._static_y=torch.cat([self.standing_teacher(TensorDict({'policy':x},batch_size=[len(x)])).clone() for x in self._static_x.split(2048)])
        self.static_coef=float(stopping_static_kl_coef)
        self._capture_action_weight=torch.ones(23,device=self.device);self._capture_action_weight[[1,2,5,7,8,11,12]]=.05
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'static_sha'):
            m.update(stopping_version='dynamic_balance_authority_v14',stopping_gate='high_vx>=2.05_zero;low_speed_activity_floor0.1;balance_authority_at_zero',
                stopping_exploration_profile='std=clamp(base_std*balance_gate_v14,min0.001)',
                stopping_heading_observation='persistent_incoming_heading_blended_by_command_speed_only;1129_ABI',
                stopping_capture_regularization='weighted_action_KL;pitch_and_arms1;steering0.05',
                stopping_capture_action_weights=self._capture_action_weight.detach().cpu().tolist(),
                stopping_static_replay_sha256=self.static_sha,stopping_static_kl_coef=self.static_coef)
        return m
    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='incoming_course_capture_v8':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Balance migration requires the selected physically checked v8 candidate')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected balance source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected balance source AMP')
            current=self._checkpoint_metadata();changed={k for k in set(saved)|set(current) if saved.get(k)!=current.get(k)}
            allowed={'stopping_version','stopping_fixed_learning_rate','stopping_capture_policy_sha256','stopping_capture_replay_sha256','stopping_capture_rehearsal_coef','stopping_bootstrap','stopping_braking_prefix_coef','stopping_low_walk_rehearsal_coef','stopping_rsi_recovery_coef','stopping_exploration_profile','stopping_capture_regularization','stopping_capture_kl_coef','stopping_heading_observation','stopping_gate','stopping_capture_action_weights','stopping_static_replay_sha256','stopping_static_kl_coef'}
            if not changed<=allowed or not {'stopping_version','stopping_gate','stopping_heading_observation'}<=changed:raise ValueError('Unreviewed balance changes '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v14] Dynamic balance authority and persistent observable goal; frozen running base and all PPO/AMP/Adam state retained; static behavior requires requalification',flush=True)
        return super().load(state,load_cfg,strict)
    def policy_regularization_loss(self,obs):
        loss=PM01StopV2AMP.policy_regularization_loss(self,obs)
        for name,x,y,coef,weight in [('stop_reference_kl',self._capture_x,self._capture_y,self.capture_kl_coef,self._capture_action_weight),('static_reference_kl',self._static_x,self._static_y,self.static_coef,1.)]:
            ids=torch.randint(len(x),(256,),device=self.device);a=x[ids]
            mean=self.actor(TensorDict({'policy':a},batch_size=[len(a)]));std=(self.actor.distribution.std_param[None,:]*balance_gate(a)).clamp_min(.001)
            kl=.5*(((mean-y[ids])/std).square()*weight).sum(1).mean()
            term=coef*kl;loss=term if loss is None else loss+term
            self._last_standing_losses[name]=float(kl.detach())
            if name=='stop_reference_kl':self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-y[ids]).square().mean().detach())
        return loss
