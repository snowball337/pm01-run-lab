"""Steering-only continuation from a physically qualified nominal capture actor."""
from copy import deepcopy
from pathlib import Path
import hashlib,torch
from tensordict import TensorDict
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v15 import PM01StopV15AMP
from .gated_model_v20 import steering_gate,STEERING_IDS

class PM01StopV20AMP(PM01StopV15AMP):
    def __init__(self,*args,steering_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        p=Path(steering_parent_checkpoint);self.steering_parent_sha=hashlib.sha256(p.read_bytes()).hexdigest()
        self._steering_parent=torch.load(p,map_location='cpu',mmap=True,weights_only=False)
        base=[v for k,v in self.actor.named_parameters() if not k.startswith(('correction_mlp.','steering_head.'))]+list(self.critic.parameters())
        direct=list(self.actor.correction_mlp.parameters());steer=list(self.actor.steering_head.parameters())
        assert [len(base),len(direct),len(steer)]==[25,6,2]
        defaults={k:v for k,v in self.optimizer.defaults.items() if k!='lr'}
        self.optimizer=type(self.optimizer)([dict(params=base,lr=3.e-6),dict(params=direct,lr=1.e-4),dict(params=steer,lr=1.e-4)],**defaults)

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'steering_parent_sha'):
            m.update(stopping_version='frozen_capture_steering_only_v20',stopping_steering_parent_sha256=self.steering_parent_sha,
                stopping_actor_architecture='frozen_full_v19_plus_zero_initialized1129_to7_steering_linear_one_graph',
                stopping_steering_ids=list(STEERING_IDS),stopping_steering_bound=.05,
                stopping_steering_gate='moving_vx_only;zero_at_vx0_and_vx>=2.05',
                stopping_exploration_profile='steering_std0.01_times_gate;all_other_std0.001',
                stopping_optimizer='old_two_groups31_parameters_and_moments_retained;new2_tensors_lr1e-4',
                stopping_regularization='selected_source_steering_KL_mean0.001;incremental_steering_mirror0.05;no_pitch_or_arm_change',
                stopping_precision='float32_IEEE_TF32_disabled_train_and_inference')
        return m

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='frozen_capture_direct_proprio_correction_v19':
            p=self._steering_parent
            if saved!=p['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=p['amp_state']['policy_iteration']:raise ValueError('Steering migration requires selected nominal capture source')
            for k in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[k],p[k]):raise ValueError('Unexpected steering parent '+k)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],p['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected steering parent AMP')
            incoming=dict(state);actor=deepcopy(self.actor.state_dict());actor.update(state['actor_state_dict']);incoming['actor_state_dict']=actor
            old=state['optimizer_state_dict'];new=deepcopy(self.optimizer.state_dict())
            assert [len(g['params']) for g in old['param_groups']]==[25,6]
            for i in range(2):
                assert new['param_groups'][i]['params']==old['param_groups'][i]['params']
                new['param_groups'][i]=deepcopy(old['param_groups'][i])
            new['state']=deepcopy(old['state']);incoming['optimizer_state_dict']=new
            incoming['amp_state']=dict(state['amp_state']);incoming['amp_state']['metadata']=self._checkpoint_metadata();state=incoming
            print('[STOP v20] Freeze selected full capture actor; add7 bounded steering outputs; preserve every existing optimizer/critic/AMP state',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            self.learning_rate=3.e-6
            for group,lr in zip(self.optimizer.param_groups,[3.e-6,1.e-4,1.e-4]):group['lr']=lr
        return result

    def policy_regularization_loss(self,obs):
        ids=torch.randint(len(self._capture_x),(256,),device=self.device);x=self._capture_x[ids]
        o=TensorDict({'policy':x},batch_size=[len(x)])
        with torch.no_grad():target=self.actor.source_mean(o)
        mean=self.actor(o);delta=mean-target
        kl=(.5*(delta[:,STEERING_IDS]/self.actor.action_std(x)[:,STEERING_IDS]).square()).mean()
        loss=.001*steering_gate(obs['policy']).mean().detach()*kl
        self._last_standing_losses.update(stop_reference_kl=float(kl.detach()),static_reference_kl=0.,successful_stop_rehearsal_mse=float(delta.square().mean().detach()))
        if self.symmetry:
            sample=obs[torch.randperm(len(obs),device=self.device)[:256]];augmentation=self.symmetry['data_augmentation_func']
            augmented,_=augmentation(obs=sample,actions=None,env=self.symmetry['_env'])
            with torch.no_grad():source=self.actor.source_mean(augmented)
            residual=self.actor(augmented)-source;count=len(sample)
            _,mirrored=augmentation(obs=None,actions=residual[:count],env=self.symmetry['_env'])
            symmetry=(residual[count:]-mirrored[count:].detach()).square().mean();loss=loss+self.symmetry['mirror_loss_coeff']*symmetry
            self._last_standing_losses['incremental_steering_symmetry_mse']=float(symmetry.detach())
        return loss
