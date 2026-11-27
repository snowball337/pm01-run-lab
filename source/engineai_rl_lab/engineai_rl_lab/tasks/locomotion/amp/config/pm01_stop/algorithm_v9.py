"""Preserve measured successful stops; retire the temporary walking bootstrap."""
from pathlib import Path
import hashlib,torch
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v8 import PM01StopV8AMP
from .algorithm_v2 import PM01StopV2AMP
from .gated_model import skill_gate

class PM01StopV9AMP(PM01StopV8AMP):
    def __init__(self,*args,stopping_capture_checkpoint,stopping_capture_replays,stopping_capture_rehearsal_coef=10.,**kwargs):
        super().__init__(*args,**kwargs)
        p=Path(stopping_capture_checkpoint);self.capture_policy_sha=hashlib.sha256(p.read_bytes()).hexdigest()
        self._rehearsal_parent=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
        self.capture_replay_sha=[];xs=[];ys=[]
        for path in stopping_capture_replays:
            p=Path(path);self.capture_replay_sha.append(hashlib.sha256(p.read_bytes()).hexdigest())
            d=torch.load(p,map_location='cpu',mmap=True,weights_only=False);keep=(~d['heldout'])&(skill_gate(d['policy_observations']).squeeze(1)>0)
            xs.append(d['policy_observations'][keep]);ys.append(d['target_actions'][keep])
        self._capture_x=torch.cat(xs).to(self.device);self._capture_y=torch.cat(ys).to(self.device)
        if len(self._capture_x)<256:raise ValueError('Insufficient physically qualified stopping rehearsal')
        self.capture_coef=float(stopping_capture_rehearsal_coef)
    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'capture_coef'):
            m.update(stopping_version='successful_stop_rehearsal_v9',stopping_fixed_learning_rate=3.e-6,
                stopping_capture_policy_sha256=self.capture_policy_sha,stopping_capture_replay_sha256=self.capture_replay_sha,
                stopping_capture_rehearsal_coef=self.capture_coef,stopping_bootstrap='retired_v3_prefix_and_walking_recovery_after_capture_learned')
        return m
    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='incoming_course_capture_v8':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Stop rehearsal requires selected physically checked v8 candidate')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected rehearsal source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected rehearsal source AMP')
            current=self._checkpoint_metadata();changed={k for k in set(saved)|set(current) if saved.get(k)!=current.get(k)}
            expected={'stopping_version','stopping_fixed_learning_rate','stopping_capture_policy_sha256','stopping_capture_replay_sha256','stopping_capture_rehearsal_coef','stopping_bootstrap','stopping_braking_prefix_coef','stopping_low_walk_rehearsal_coef','stopping_rsi_recovery_coef'}
            if changed!=expected:raise ValueError('Unreviewed rehearsal objective change '+str(changed))
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
            print('[STOP v9] Preserve successful physical stops, retire walking bootstrap, LR 3e-6; all PPO/AMP/Adam state retained',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            self.learning_rate=3.e-6
            for group in self.optimizer.param_groups:group['lr']=self.learning_rate
        return result
    def policy_regularization_loss(self,obs):
        loss=PM01StopV2AMP.policy_regularization_loss(self,obs)
        ids=torch.randint(len(self._capture_x),(512,),device=self.device)
        pred=self.actor(TensorDict({'policy':self._capture_x[ids]},batch_size=[len(ids)]))
        error=((pred-self._capture_y[ids]).square()*self._rehearsal_joint_weight).mean()
        term=self.capture_coef*error;loss=term if loss is None else loss+term
        self._last_standing_losses['successful_stop_rehearsal_mse']=float(error.detach())
        return loss
