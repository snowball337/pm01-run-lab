"""Authority-aware Adam and an actor-only trust region for bounded steering."""
from pathlib import Path
import hashlib,torch
from rsl_rl.algorithms import PPO
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v20 import PM01StopV20AMP
from .gated_model_v20 import steering_gate,STEERING_IDS

class PM01StopV21AMP(PM01StopV20AMP):
    def __init__(self,*args,trust_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        p=Path(trust_parent_checkpoint);self.trust_parent_sha=hashlib.sha256(p.read_bytes()).hexdigest()
        self._trust_parent=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
        self.trust_mean_limit=.01;self.trust_max_limit=.10
        self._trust_running=False;self._trust_authority=False;self._trust_locked=False
        vx=self._capture_x[:,1125];self._trust_reference_ids=((vx>.05)&(vx<2.05)).nonzero().flatten()
        self.optimizer.register_step_pre_hook(self._pre_step)
        self.optimizer.register_step_post_hook(self._post_step)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'trust_parent_sha'):
            m.update(stopping_version='authority_and_trust_guarded_steering_v21',
                stopping_trust_parent_sha256=self.trust_parent_sha,stopping_steering_learning_rate=1.e-5,
                stopping_policy_gradient='stop_profiles_with_moving_steering_authority_only',
                stopping_adam_gate='grad_None_when_no_authority_or_actor_trust_budget_exhausted;critic_continues;moments_not_reset',
                stopping_actor_trust='per_rollout_mean_KL<=0.01_max<=0.10;1536_active_onpolicy_plus512_reference_states;backtrack_new_steering_only')
        return m

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='frozen_capture_steering_only_v20':
            p=self._trust_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Trust migration requires selected nominally stable steering parent')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected trust source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected trust source AMP')
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v21] Same actor/critic/AMP/Adam state; explicit steering LR1e-5, no-authority Adam skip and actor trust guard',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:self.optimizer.param_groups[2]['lr']=1.e-5
        return result

    def compute_returns(self,obs):
        PPO.compute_returns(self,obs)
        raw=self.storage.observations['policy'];context=self.storage.observations['locomotion_context']
        flat=raw.flatten(0,1);authority=steering_gate(flat).reshape(raw.shape[:2])>0
        mask=authority&(context[...,0]>.5);adv=self.storage.advantages
        if mask.any():
            selected=adv[mask];adv[mask]=(selected-selected.mean())/(selected.std(unbiased=False)+1e-8)
        adv[~mask]=0.;self._last_learning_fraction=float(mask.float().mean())

    @torch.no_grad()
    def _delta(self):
        return .05*self._trust_gate*torch.tanh(self.actor.steering_head(self._trust_z))

    @torch.no_grad()
    def _start_trust(self,active_raw):
        self._trust_running=True;self._trust_authority=len(active_raw)>0;self._trust_locked=False
        self._trust_max_mean=0.;self._trust_max_sample=0.;self._trust_backtracks=0;self._trust_rejections=0
        self._trust_skipped=0
        if not self._trust_authority:return
        active=active_raw[torch.randperm(len(active_raw),device=self.device)[:1536]]
        ids=self._trust_reference_ids[torch.randint(len(self._trust_reference_ids),(512,),device=self.device)]
        raw=torch.cat([active,self._capture_x[ids]])
        self._trust_z=self.actor.obs_normalizer(raw).detach();self._trust_gate=steering_gate(raw)
        self._trust_std=self.actor.action_std(raw)[:,STEERING_IDS]
        self._trust_old=self._delta().clone()
        self._trust_previous=[p.detach().clone() for p in self.actor.steering_head.parameters()]

    def _pre_step(self,optimizer,args,kwargs):
        if self._trust_running and (not self._trust_authority or self._trust_locked):
            for p in self.actor.steering_head.parameters():p.grad=None
            self._trust_skipped+=1

    @torch.no_grad()
    def _post_step(self,optimizer,args,kwargs):
        if not self._trust_running or not self._trust_authority or self._trust_locked:return
        params=list(self.actor.steering_head.parameters());proposal=[p.detach().clone() for p in params]
        accepted=False
        for attempt in range(21):
            if attempt:
                scale=.5**attempt
                for p,before,after in zip(params,self._trust_previous,proposal):p.copy_(before+scale*(after-before))
                self._trust_backtracks+=1
            kl=(.5*((self._delta()-self._trust_old)/self._trust_std).square()).sum(1)
            mean=float(kl.mean());peak=float(kl.max())
            if mean<=self.trust_mean_limit+1e-8 and peak<=self.trust_max_limit+1e-8:
                accepted=True;break
        if not accepted:
            for p,before in zip(params,self._trust_previous):p.copy_(before)
            self._trust_rejections+=1;self._trust_locked=True
        else:
            self._trust_max_mean=max(self._trust_max_mean,mean);self._trust_max_sample=max(self._trust_max_sample,peak)
            self._trust_previous=[p.detach().clone() for p in params]
            self._trust_locked=mean>=.9*self.trust_mean_limit or peak>=.9*self.trust_max_limit

    def update(self):
        raw=self.storage.observations['policy'].flatten(0,1)
        context=self.storage.observations['locomotion_context'].flatten(0,1)
        keep=(steering_gate(raw).squeeze(1)>0)&(context[:,0]>.5)
        self._start_trust(raw[keep])
        try:
            result=super().update()
            result.update(steering_trust_mean_kl=self._trust_max_mean,steering_trust_max_kl=self._trust_max_sample,
                steering_trust_backtracks=float(self._trust_backtracks),steering_trust_rejections=float(self._trust_rejections),
                steering_adam_skipped_steps=float(self._trust_skipped),steering_learning_rate=1.e-5)
            return result
        finally:
            self._trust_running=False
            for name in ['_trust_z','_trust_gate','_trust_std','_trust_old','_trust_previous']:
                if hasattr(self,name):delattr(self,name)
