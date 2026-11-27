"""Walking-leg prior plus accepted-run rehearsal; deployment remains one actor."""
from pathlib import Path
import hashlib,torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import tensor_state_equal
from .algorithm_v3 import PM01StopV3AMP


class PM01StopV4AMP(PM01StopV3AMP):
    def __init__(self,*args,stopping_v3_checkpoint,stopping_walking_checkpoint,stopping_run_rehearsal,
                 stopping_walking_coef=2.,stopping_rehearsal_coef=20.,**kwargs):
        super().__init__(*args,**kwargs)
        self.walking_coef=float(stopping_walking_coef);self.rehearsal_coef=float(stopping_rehearsal_coef)
        def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.v3_parent_sha=digest(stopping_v3_checkpoint)
        self.walking_sha=digest(stopping_walking_checkpoint)
        self.rehearsal_sha=digest(stopping_run_rehearsal)
        self._v3_parent=torch.load(stopping_v3_checkpoint,map_location='cpu',mmap=True,weights_only=False)
        self.walking_teacher=MLPModel(TensorDict({'policy':torch.zeros(1,1128,device=self.device)},batch_size=[1]),
            {'actor':['policy']},'actor',23,hidden_dims=[512,256,128],activation='elu',obs_normalization=True,
            distribution_cfg=dict(class_name='rsl_rl.modules.distribution:GaussianDistribution',init_std=1.,std_type='scalar')).to(self.device).eval()
        self.walking_teacher.load_state_dict(torch.load(stopping_walking_checkpoint,map_location='cpu',mmap=True,weights_only=False)['actor_state_dict'],strict=True)
        for p in self.walking_teacher.parameters():p.requires_grad_(False)
        data=torch.load(stopping_run_rehearsal,map_location='cpu',mmap=True,weights_only=False)
        keep=(~data['standing'])&(~data['heldout'])
        self._rehearsal_x=data['policy_observations'][keep].to(self.device)
        self._rehearsal_y=data['target_actions'][keep].to(self.device)
        self._rehearsal_early=(data['t'][keep].to(self.device)<3.).nonzero().flatten()
        scales=self._rehearsal_y.new_tensor([.5,.2,.2,.5,.5,.2,.5,.2,.2,.5,.5,.2]+[.2]*11)
        weights=(scales/scales.mean()).square()
        weights[[1,2,5,7,8,11,12]]*=3.
        self._rehearsal_joint_weight=weights

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'rehearsal_sha'):
            result.update(stopping_version='gentle_stop_v4',stopping_v3_parent_sha256=self.v3_parent_sha,
                stopping_walking_teacher_sha256=self.walking_sha,stopping_walking_adapter='verified_1128_prefix_J00_to_J22_legs_only_cmd0.5_to0.8',
                stopping_walking_coef=self.walking_coef,stopping_run_rehearsal_sha256=self.rehearsal_sha,
                stopping_rehearsal_coef=self.rehearsal_coef,stopping_rehearsal='training_envs_only_half_cold_start_256_samples_per_minibatch',
                stopping_reward_version='velocity_l2_weight10_zero_continuous_all_stop_swing_guard_off_v4')
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and saved.get('stopping_version')=='gentle_stop_v3':
            parent=self._v3_parent
            if saved!=parent['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=parent['amp_state']['policy_iteration']:
                raise ValueError('Expected the selected v3 parent')
            for key in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[key],parent[key]):raise ValueError('Unexpected v3 parent '+key)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],parent['amp_state']['discriminator_state_dict']):raise ValueError('Unexpected v3 discriminator')
            state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            state['stopping_walking_teacher']=self.walking_teacher.state_dict()
            print('[STOP v4] Explicit walking prior/rehearsal objective update, continuous PPO/AMP state',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp:
            if 'stopping_walking_teacher' not in state:raise ValueError('Missing walking teacher')
            self.walking_teacher.load_state_dict(state['stopping_walking_teacher'],strict=True)
        return result

    def save(self):
        state=super().save();state['stopping_walking_teacher']=self.walking_teacher.state_dict()
        return state

    def policy_regularization_loss(self,obs):
        loss=super().policy_regularization_loss(obs)
        ctx=obs['locomotion_context'];cmd=obs['policy_command'];valid=obs['amp_valid'][:,0]>.5
        speed=obs['disc'][:,-1,49]
        mask=(ctx[:,0]>.5)&(cmd[:,0]>=.5)&(cmd[:,0]<=.8)&(speed.abs()<1.2)&(obs['disc'][:,-1,54]<-.85)&valid
        if mask.any():
            x=obs['policy'][mask]
            with torch.no_grad():target=self.walking_teacher(TensorDict({'policy':x[...,:1128]},batch_size=[len(x)]))
            error=(self.actor(obs[mask])[:,:12]-target[:,:12]).square().mean()
            term=self.walking_coef*error;loss=term if loss is None else loss+term
            self._last_standing_losses['walking_teacher_leg_action_mse']=float(error.detach())
        count=len(self._rehearsal_x)
        early=self._rehearsal_early[torch.randint(len(self._rehearsal_early),(128,),device=self.device)]
        ids=torch.cat([early,torch.randint(count,(128,),device=self.device)])
        output=self.actor(TensorDict({'policy':self._rehearsal_x[ids]},batch_size=[len(ids)]))
        error=((output-self._rehearsal_y[ids]).square()*self._rehearsal_joint_weight).mean()
        term=self.rehearsal_coef*error
        self._last_standing_losses['accepted_run_rehearsal_mse']=float(error.detach())
        return term if loss is None else loss+term
