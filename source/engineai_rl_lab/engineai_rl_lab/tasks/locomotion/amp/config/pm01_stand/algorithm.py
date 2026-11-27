"""Task-only standing, run-only AMP and an explicit compatible v2-state migration."""
from copy import deepcopy
from pathlib import Path
import hashlib
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.algorithm import PM01RunTurnV2AMP
from .pose import POSE_SHA256

VERSION='pm01_standing_foundation_v1'


def tensor_state_equal(a,b):
    return a.keys()==b.keys() and all(torch.equal(a[k].detach().cpu(),b[k].detach().cpu()) for k in a)


class PM01StandAMP(PM01RunTurnV2AMP):
    def __init__(self,*args,standing_run_teacher_checkpoint,standing_run_anchor_coef=2.,standing_action_prior_coef=.02,standing_allow_objective_update=False,standing_only_policy_gradient=False,standing_policy_gradient_max_vx=.1,**kwargs):
        super().__init__(*args,**kwargs)
        self.standing_run_anchor_coef=float(standing_run_anchor_coef)
        self.standing_action_prior_coef=float(standing_action_prior_coef)
        self.standing_allow_objective_update=bool(standing_allow_objective_update)
        self.standing_only_policy_gradient=bool(standing_only_policy_gradient)
        self.standing_policy_gradient_max_vx=float(standing_policy_gradient_max_vx)
        if self.standing_only_policy_gradient and self.normalize_advantage_per_mini_batch:
            raise ValueError('Standing gradient mask requires global, not minibatch, advantage normalization')
        source=Path(standing_run_teacher_checkpoint).resolve()
        h=hashlib.sha256()
        with source.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        self.standing_parent_sha256=h.hexdigest()
        saved=torch.load(source,map_location='cpu',weights_only=False,mmap=True)
        self.running_teacher=deepcopy(self.actor).eval()
        self.running_teacher.load_state_dict(saved['actor_state_dict'],strict=True)
        for p in self.running_teacher.parameters():p.requires_grad_(False)
        self._parent_identity=dict(actor=saved['actor_state_dict'],critic=saved['critic_state_dict'],
            discriminator=saved['amp_state']['discriminator_state_dict'],iteration=saved['amp_state']['policy_iteration'])
        self._last_standing_losses={}

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        # During super().__init__, the subclass fields have not been initialized yet.
        if not hasattr(self,'standing_parent_sha256'):return result
        result.update(standing_version=VERSION,standing_pose_sha256=POSE_SHA256,
            standing_parent_sha256=self.standing_parent_sha256,
            standing_run_anchor_coef=self.standing_run_anchor_coef,
            standing_action_prior_coef=self.standing_action_prior_coef,
            standing_style='excluded_from_discriminator_task_reward_only',
            standing_observation_normalization='frozen_parent_actor_critic')
        if self.standing_only_policy_gradient:
            result['standing_policy_gradient']='new_skill_only_rehearsal_v1'
            result['standing_policy_gradient_max_vx']=self.standing_policy_gradient_max_vx
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        current=self._checkpoint_metadata()
        if load_amp and saved.get('standing_version')==VERSION and saved!=current:
            changed={key for key in set(saved)|set(current) if saved.get(key)!=current.get(key)}
            allowed={'standing_action_prior_coef','standing_policy_gradient','standing_policy_gradient_max_vx'}
            if self.standing_allow_objective_update and changed<=allowed:
                print('[STAND] Explicit auxiliary objective update '+str({key:(saved.get(key),current.get(key)) for key in changed})+'; all PPO/AMP state retained',flush=True)
                state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
        if load_amp and 'standing_version' not in state.get('amp_state',{}).get('metadata',{}):
            # Only the explicitly selected, byte-equivalent policy/value/discriminator
            # state can seed this new objective. No v1 or arbitrary checkpoint migration.
            saved_meta=state['amp_state']['metadata']
            base_meta=super()._checkpoint_metadata()
            identity=self._parent_identity
            if saved_meta!=base_meta or state['amp_state']['policy_iteration']!=identity['iteration']:
                raise ValueError('Standing migration requires the selected compatible v2 parent')
            for name,key in [('actor','actor_state_dict'),('critic','critic_state_dict')]:
                if not tensor_state_equal(state[key],identity[name]):raise ValueError('Unexpected standing parent '+name)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],identity['discriminator']):
                raise ValueError('Unexpected parent discriminator; do not silently reset AMP')
            state=dict(state)
            state['amp_state']=dict(state['amp_state'])
            state['amp_state']['metadata']=self._checkpoint_metadata()
            state['standing_running_teacher']=self.running_teacher.state_dict()
            print('[STAND] Explicit v2 -> standing objective migration; PPO/AMP/normalizers/replay retained; teacher '+self.standing_parent_sha256,flush=True)
        with torch.inference_mode(False),torch.no_grad():
            for module in self.running_teacher.modules():
                for name,buffer in list(module._buffers.items()):
                    if buffer is not None and torch.is_inference(buffer):module._buffers[name]=buffer.detach().clone()
        result=super().load(state,load_cfg,strict)
        for model in [self.actor,self.critic]:
            normalizer=model.obs_normalizer
            if hasattr(normalizer,'until'):normalizer.until=int(normalizer.count)
        if load_amp:
            if 'standing_running_teacher' not in state:raise ValueError('Missing standing run teacher')
            self.running_teacher.load_state_dict(state['standing_running_teacher'],strict=True)
        return result

    def process_env_step(self,obs,rewards,dones,extras):
        super().process_env_step(obs,rewards,dones,extras)
        if 'log' not in extras:return
        command=obs['policy_command'];standing=command.norm(dim=1)<=1e-4;moving=~standing
        done=dones.bool();timeouts=extras.get('time_outs',torch.zeros_like(done)).bool()
        extras['log'].update({'Stand/standing_done_count':(done&standing).sum().float(),
            'Stand/standing_fall_count':(done&standing&~timeouts).sum().float(),
            'Stand/running_done_count':(done&moving).sum().float(),
            'Stand/running_fall_count':(done&moving&~timeouts).sum().float(),
            'Stand/running_expert_coverage':self.data_loader.condition_support_mask(command[moving]).float().mean() if moving.any() else rewards.new_tensor(0.)})

    def save(self):
        state=super().save()
        state['standing_running_teacher']=self.running_teacher.state_dict()
        return state

    def policy_regularization_loss(self,obs):
        commands=obs['policy_command']
        valid=obs['amp_valid'].squeeze(-1)>.5
        moving=(commands[:,0]>.1)&valid
        standing=(commands.norm(dim=1)<=1e-4)&valid
        loss=None
        if moving.any():
            with torch.no_grad():target=self.running_teacher(obs[moving])
            error=(self.actor(obs[moving])-target).square().mean()
            loss=self.standing_run_anchor_coef*error
            self._last_standing_losses['run_teacher_action_mse']=float(error.detach())
        if standing.any():
            # A small default-action prior helps bootstrap the selected pose but
            # does not fix joints or prevent nonzero learned balance corrections.
            prior=self.actor(obs[standing]).square().mean()
            term=self.standing_action_prior_coef*prior
            loss=term if loss is None else loss+term
            self._last_standing_losses['standing_action_prior']=float(prior.detach())
        return loss

    def compute_returns(self,obs):
        super().compute_returns(obs)
        if not self.standing_only_policy_gradient:return
        command=self.storage.observations['policy_command']
        mask=command[...,0]<self.standing_policy_gradient_max_vx
        advantages=self.storage.advantages
        if mask.any():
            selected=advantages[mask]
            advantages[mask]=(selected-selected.mean())/(selected.std(unbiased=False)+1e-8)
        advantages[~mask]=0.
        self._last_learning_fraction=float(mask.float().mean())

    def update(self):
        loss=super().update()
        loss.update(self._last_standing_losses)
        if self.standing_only_policy_gradient:loss['new_skill_policy_gradient_fraction']=self._last_learning_fraction
        return loss
