"""Consolidate the successful smooth-stop controller and train all endpoint rates."""
import hashlib,torch
from pathlib import Path
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v14 import PM01StopV14AMP
from .algorithm_v2 import PM01StopV2AMP
from .gated_model_v14 import balance_gate
class PM01StopV15AMP(PM01StopV14AMP):
    def __init__(self,*args,stopping_capture_replays,**kwargs):
        self._smooth_paths=list(stopping_capture_replays)
        super().__init__(*args,stopping_capture_replays=stopping_capture_replays,**kwargs)
        xs=[];ys=[];settled=[]
        for path in self._smooth_replay_paths:
            d=torch.load(path,map_location='cpu',mmap=True,weights_only=False);keep=(~d['heldout'])&(balance_gate(d['policy_observations']).squeeze(1)>0)
            xs.append(d['policy_observations'][keep]);ys.append(d['target_actions'][keep]);settled.append(d['settled'][keep])
        self._capture_x=torch.cat(xs).to(self.device);self._capture_y=torch.cat(ys).to(self.device);self._capture_settled=torch.cat(settled).to(self.device)
        self.smooth_profile=True
    @property
    def _smooth_replay_paths(self):return self._smooth_paths
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'smooth_profile'):
            m.update(stopping_version='smooth_profile_endpoint_rehearsal_v15',stopping_command_profile='constant_a_to0.6_then_quadratic_velocity_tail_zero_final_acceleration',
                stopping_tail_speed=.6,stopping_heading_observation_gain=1.,stopping_training_deceleration_choices=[.3,.4,.5],
                stopping_capture_regularization='measured_smooth_profile;moving_steer0.05;settled_all_actions1;all_low_gate_frames_retained')
        return m
    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False);saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='dynamic_balance_authority_v14':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Smooth migration requires selected v14 checkpoint')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected smooth source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected smooth source AMP')
            current=self._checkpoint_metadata();changed={k for k in set(saved)|set(current) if saved.get(k)!=current.get(k)}
            allowed={'stopping_version','stopping_capture_policy_sha256','stopping_capture_replay_sha256','stopping_capture_regularization','stopping_command_profile','stopping_tail_speed','stopping_heading_observation_gain','stopping_training_deceleration_choices'}
            if not changed<=allowed or not {'stopping_version','stopping_command_profile','stopping_capture_policy_sha256'}<=changed:raise ValueError('Unreviewed smooth profile changes '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v15] Explicit smooth command profile, endpoint sampling and measured successful replay; actor/critic/PPO/AMP/Adam retained',flush=True)
        return super().load(state,load_cfg,strict)
    def policy_regularization_loss(self,obs):
        loss=PM01StopV2AMP.policy_regularization_loss(self,obs)
        for name,x,y,coef in [('stop_reference_kl',self._capture_x,self._capture_y,self.capture_kl_coef),('static_reference_kl',self._static_x,self._static_y,self.static_coef)]:
            ids=torch.randint(len(x),(256,),device=self.device);a=x[ids]
            mean=self.actor(TensorDict({'policy':a},batch_size=[len(a)]));std=(self.actor.distribution.std_param[None,:]*balance_gate(a)).clamp_min(.001)
            weight=torch.where(self._capture_settled[ids,None],torch.ones_like(mean),self._capture_action_weight[None,:]) if name=='stop_reference_kl' else 1.
            kl=.5*(((mean-y[ids])/std).square()*weight).sum(1).mean();term=coef*kl;loss=term if loss is None else loss+term
            self._last_standing_losses[name]=float(kl.detach())
            if name=='stop_reference_kl':self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-y[ids]).square().mean().detach())
        return loss
