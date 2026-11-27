"""Preserve all old PPO/AMP state, add Adam state only for a new residual head."""
from copy import deepcopy
import torch
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v15 import PM01StopV15AMP
from .gated_model_v19 import correction_gate


class PM01StopV19AMP(PM01StopV15AMP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        old=[p for name,p in self.actor.named_parameters() if not name.startswith('correction_mlp.')]+list(self.critic.parameters())
        new=list(self.actor.correction_mlp.parameters())
        assert len(old)==25 and len(new)==6
        defaults={k:v for k,v in self.optimizer.defaults.items() if k!='lr'}
        self.optimizer=type(self.optimizer)([dict(params=old,lr=3.e-6),dict(params=new,lr=1.e-4)],**defaults)
        self.correction_version=True

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'correction_version'):
            m.update(stopping_version='frozen_capture_direct_proprio_correction_v19',
                stopping_correction_architecture='frozen_v14_controller;normalized1129_to128_to64_to13_zero_init;arms_exact',
                stopping_correction_gate='zero_vx>=2.05_and_quiet_static;max(command_vx/0.15,pose_recovery,qvel_recovery,tilt_recovery)',
                stopping_correction_bounds=[.1]*13+[0.]*10,
                stopping_exploration_profile='std=max(0.1*correction_bounds*correction_gate,0.001)',
                stopping_correction_optimizer='old25_parameters_and_moments_retained_lr3e-6;new6_parameters_lr1e-4',
                stopping_capture_regularization='controlled_mean_KL_capture0.001_and_source_core_static0.02;incremental_mirror0.05',
                stopping_precision='float32_IEEE_TF32_disabled_train_and_inference',stopping_correction_symmetry='full_actor_mirror_loss_diagnostic_only;incremental_residual_mirror_loss0.05')
        return m

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='dynamic_balance_authority_v14':
            p=self._rehearsal_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Correction migration requires explicitly selected physical source')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected correction source '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected correction discriminator')
            incoming=dict(state);actor=deepcopy(self.actor.state_dict());actor.update(state['actor_state_dict']);incoming['actor_state_dict']=actor
            old_opt=state['optimizer_state_dict'];new_opt=deepcopy(self.optimizer.state_dict())
            if len(old_opt['param_groups'])!=1 or len(old_opt['param_groups'][0]['params'])!=25:raise ValueError('Unexpected source Adam layout')
            old_ids=old_opt['param_groups'][0]['params'];new_ids=new_opt['param_groups'][0]['params']
            new_opt['param_groups'][0].update({k:v for k,v in old_opt['param_groups'][0].items() if k!='params'})
            new_opt['state']={new:deepcopy(old_opt['state'][old]) for old,new in zip(old_ids,new_ids) if old in old_opt['state']}
            incoming['optimizer_state_dict']=new_opt;incoming['amp_state']=dict(state['amp_state']);incoming['amp_state']['metadata']=self._checkpoint_metadata();state=incoming
            print('[STOP v19] Entire source controller frozen; zero-initialized bounded residual; all existing critic/AMP/Adam state retained',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            self.learning_rate=3.e-6
            self.optimizer.param_groups[0]['lr']=3.e-6;self.optimizer.param_groups[1]['lr']=1.e-4
        return result

    def _frozen_core(self,raw):
        from .gated_model_v14 import balance_gate
        with torch.no_grad():
            z=self.actor.obs_normalizer(raw);b=self.actor.mlp(z);h=self.actor.skill_mlp(z);g=balance_gate(raw)
            return torch.where(g<=0,b,torch.where(g>=1,h,b+g*(h-b)))
    def policy_regularization_loss(self,obs):
        from .algorithm_v18 import PM01StopV18AMP
        loss=PM01StopV18AMP.policy_regularization_loss(self,obs)
        if self.symmetry:
            ix=torch.randperm(len(obs),device=self.device)[:256];sample=obs[ix]
            augmentation=self.symmetry['data_augmentation_func']
            augmented,_=augmentation(obs=sample,actions=None,env=self.symmetry['_env'])
            delta=self.actor(augmented)-self._frozen_core(augmented['policy'])
            count=len(sample);_,mirrored=augmentation(obs=None,actions=delta[:count],env=self.symmetry['_env'])
            symmetry=(delta[count:]-mirrored[count:].detach()).square().mean()
            loss=loss+self.symmetry['mirror_loss_coeff']*symmetry
            self._last_standing_losses['incremental_correction_symmetry_mse']=float(symmetry.detach())
        return loss
