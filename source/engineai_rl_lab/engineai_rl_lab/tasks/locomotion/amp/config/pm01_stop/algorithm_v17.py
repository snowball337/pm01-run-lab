"""Preserve all old PPO/AMP state, add Adam state only for a new residual head."""
from copy import deepcopy
import torch
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v15 import PM01StopV15AMP
from .gated_model_v17 import correction_gate


class PM01StopV17AMP(PM01StopV15AMP):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        old=[p for name,p in self.actor.named_parameters() if not name.startswith('correction_mlp.')]+list(self.critic.parameters())
        new=list(self.actor.correction_mlp.parameters())
        assert len(old)==25 and len(new)==4
        defaults={k:v for k,v in self.optimizer.defaults.items() if k!='lr'}
        self.optimizer=type(self.optimizer)([dict(params=old,lr=3.e-6),dict(params=new,lr=1.e-4)],**defaults)
        self.correction_version=True

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'correction_version'):
            m.update(stopping_version='frozen_capture_bounded_recovery_correction_v17',
                stopping_correction_architecture='frozen_v14_controller;hidden256_to64_to13_zero_init;arms_exact',
                stopping_correction_gate='zero_vx>=2.05_and_quiet_static;max(command_vx/0.15,pose_recovery,qvel_recovery,tilt_recovery)',
                stopping_correction_bounds=[.1]*13+[0.]*10,
                stopping_exploration_profile='std=max(0.1*correction_bounds*correction_gate,0.001)',
                stopping_correction_optimizer='old25_parameters_and_moments_retained_lr3e-6;new4_parameters_lr1e-4',
                stopping_capture_regularization='capture_KL_coef0.02_times_onpolicy_gate;steering_weight0.05;qualified_static_recovery_KL0.02',
                stopping_precision='float32_IEEE_TF32_disabled_train_and_inference')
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
            print('[STOP v17] Entire source controller frozen; zero-initialized bounded residual; all existing critic/AMP/Adam state retained',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            self.learning_rate=3.e-6
            self.optimizer.param_groups[0]['lr']=3.e-6;self.optimizer.param_groups[1]['lr']=1.e-4
        return result

    def policy_regularization_loss(self,obs):
        ids=torch.randint(len(self._capture_x),(256,),device=self.device);a=self._capture_x[ids]
        mean=self.actor(TensorDict({'policy':a},batch_size=[len(a)]));target=self._capture_y[ids]
        weights=self._capture_action_weight[None,:]
        kl=(.5*((mean-target)/self.actor.action_std(a)).square()*weights).sum(1).mean()
        loss=.02*correction_gate(obs['policy']).mean().detach()*kl
        self._last_standing_losses['stop_reference_kl']=float(kl.detach())
        self._last_standing_losses['successful_stop_rehearsal_mse']=float((mean-target).square().mean().detach())
        ids=torch.randint(len(self._static_x),(128,),device=self.device);a=self._static_x[ids];keep=correction_gate(a).squeeze(1)>0
        static_kl=mean.new_tensor(0.)
        if keep.any():
            a=a[keep];y=self._static_y[ids][keep];pred=self.actor(TensorDict({'policy':a},batch_size=[len(a)]))
            static_kl=(.5*((pred-y)/self.actor.action_std(a)).square()).sum(1).mean();loss=loss+.02*static_kl
        self._last_standing_losses['static_reference_kl']=float(static_kl.detach())
        self._last_standing_losses['correction_action_abs_max']=float((mean-target).abs().max().detach())
        return loss
