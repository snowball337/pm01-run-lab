"""Trust-limited full low-speed skill learning; immutable accepted high-speed bank."""
from copy import deepcopy
import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v15 import PM01StopV15AMP
from .algorithm_v21 import PM01StopV21AMP
from .gated_model_v14 import balance_gate

class PM01FullLowSkillAMP(PM01StopV21AMP):
    def __init__(self,*args,**kwargs):
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        PM01StopV15AMP.__init__(self,*args,**kwargs)
        actor=list(self.actor.parameters());critic=list(self.critic.parameters())
        assert [len(actor),len(critic)]==[17,8]
        defaults={k:v for k,v in self.optimizer.defaults.items() if k!='lr'}
        self.optimizer=type(self.optimizer)([dict(params=actor,lr=1.e-5),dict(params=critic,lr=3.e-5)],**defaults)
        self.trust_mean_limit=.01;self.trust_max_limit=.10
        self._trust_running=False;self._trust_authority=False;self._trust_locked=False
        self.optimizer.register_step_pre_hook(self._pre_step);self.optimizer.register_step_post_hook(self._post_step)
        self._capture_action_weight.fill_(1.)
        self.full_low_ready=True

    def _checkpoint_metadata(self):
        m=PM01StopV15AMP._checkpoint_metadata(self)
        if hasattr(self,'full_low_ready'):
            m.update(stopping_version='full_low_skill_trust_baseline_v22',stopping_fixed_learning_rate=1.e-5,
                stopping_capture_reward='incoming_course_lateral_scale0.05_w-1_heading_scale0.1_w-2_capture_pose_w-1',
                stopping_actor_architecture='original_frozen_accepted_base_plus_trainable_full23_low_skill;no_extra_NN',
                stopping_exploration_profile='explicit_raw_std_cap0.01_and_freeze;std=max(raw_std*balance_gate,0.001)',
                stopping_pg='stand_and_stop_roles_with_low_skill_authority;high_speed_bank_frozen',
                stopping_capture_regularization='mean23_action_KL:measured_source_capture0.001;qualified_static_teacher0.02',
                stopping_direction_weights=dict(heading_normalized=-2.,lateral_velocity_normalized=-1.),
                stopping_low_role_failure_terminal_cost=-200.,stopping_actor_learning_rate=1.e-5,stopping_critic_learning_rate=3.e-5,
                stopping_adam_gate='skip_low_skill_when_no_authority_or_trust_budget_exhausted;no_moment_reset',
                stopping_actor_trust='meanKL0.01_max0.10;1536_onpolicy_plus256_capture_plus256_static',
                stopping_precision='float32_IEEE_TF32_disabled_train_and_inference')
        return m

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='dynamic_balance_authority_v14':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Full low-skill migration requires selected v14 source')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected full-low source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected full-low AMP source')
            incoming=dict(state);old=state['optimizer_state_dict'];new=deepcopy(self.optimizer.state_dict())
            assert len(old['param_groups'])==1 and len(old['param_groups'][0]['params'])==25
            assert new['param_groups'][0]['params']+new['param_groups'][1]['params']==old['param_groups'][0]['params']
            for group in new['param_groups']:group.update({k:v for k,v in old['param_groups'][0].items() if k not in ['params','lr']})
            new['state']=deepcopy(old['state']);incoming['optimizer_state_dict']=new
            incoming['amp_state']=dict(state['amp_state']);incoming['amp_state']['metadata']=self._checkpoint_metadata();state=incoming
            print('[STOP v22] Original actor mean and all critic/AMP/Adam state retained; explicit sigma0.01 cap, low-skill learning, mixed roles and revised stopping rewards',flush=True)
        result=PM01StopV15AMP.load(self,state,load_cfg,strict)
        if load_amp:
            self.learning_rate=1.e-5;self.optimizer.param_groups[0]['lr']=1.e-5;self.optimizer.param_groups[1]['lr']=3.e-5
        return result

    def compute_returns(self,obs):
        PPO.compute_returns(self,obs)
        raw=self.storage.observations['policy'];ctx=self.storage.observations['locomotion_context']
        authority=balance_gate(raw.flatten(0,1)).reshape(raw.shape[:2])>0
        low=(ctx[...,0]>.5)|(raw[...,1125].abs()<=1.e-4)
        mask=authority&low;adv=self.storage.advantages
        if mask.any():
            chosen=adv[mask];adv[mask]=(chosen-chosen.mean())/(chosen.std(unbiased=False)+1.e-8)
        adv[~mask]=0.;self._last_learning_fraction=float(mask.float().mean())

    @torch.no_grad()
    def _delta(self):return self._trust_gate*self.actor.skill_mlp(self._trust_z)

    @torch.no_grad()
    def _start_trust(self,active_raw):
        self._trust_running=True;self._trust_authority=len(active_raw)>0;self._trust_locked=False
        self._trust_max_mean=0.;self._trust_max_sample=0.;self._trust_backtracks=0;self._trust_rejections=0;self._trust_skipped=0
        if not self._trust_authority:return
        active=active_raw[torch.randperm(len(active_raw),device=self.device)[:1536]]
        capture=self._capture_x[torch.randint(len(self._capture_x),(256,),device=self.device)]
        static=self._static_x[torch.randint(len(self._static_x),(256,),device=self.device)]
        raw=torch.cat([active,capture,static]);self._trust_z=self.actor.obs_normalizer(raw).detach()
        self._trust_gate=balance_gate(raw);self._trust_std=self.actor.action_std(raw)
        self._trust_old=self._delta().clone();self._trust_previous=[p.detach().clone() for p in self.actor.skill_mlp.parameters()]

    def policy_regularization_loss(self,obs):
        loss=None
        for name,x,y,coef in [('stop_reference_kl',self._capture_x,self._capture_y,self.capture_kl_coef),('static_reference_kl',self._static_x,self._static_y,self.static_coef)]:
            ids=torch.randint(len(x),(256,),device=self.device);a=x[ids]
            mean=self.actor(TensorDict({'policy':a},batch_size=[len(a)]))
            kl=(.5*((mean-y[ids])/self.actor.action_std(a)).square()).mean()
            term=coef*kl;loss=term if loss is None else loss+term
            self._last_standing_losses[name]=float(kl.detach())
            if name=='stop_reference_kl':self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-y[ids]).square().mean().detach())
        return loss

    def update(self):
        raw=self.storage.observations['policy'].flatten(0,1);ctx=self.storage.observations['locomotion_context'].flatten(0,1)
        keep=(balance_gate(raw).squeeze(1)>0)&((ctx[:,0]>.5)|(raw[:,1125].abs()<=1.e-4))
        self._start_trust(raw[keep])
        try:
            result=PM01StopV15AMP.update(self)
            result.update(low_skill_trust_mean_kl=self._trust_max_mean,low_skill_trust_max_kl=self._trust_max_sample,
                low_skill_trust_backtracks=float(self._trust_backtracks),low_skill_trust_rejections=float(self._trust_rejections),
                low_skill_adam_skipped_steps=float(self._trust_skipped),low_skill_actor_lr=1.e-5,low_skill_critic_lr=3.e-5)
            return result
        finally:
            self._trust_running=False
            for name in ['_trust_z','_trust_gate','_trust_std','_trust_old','_trust_previous']:
                if hasattr(self,name):delattr(self,name)
