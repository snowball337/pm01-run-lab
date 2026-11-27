"""Frame-major conditional AMP, terminal handling, and frozen straight-policy anchor."""
from copy import deepcopy
from pathlib import Path
import hashlib
import torch
from rsl_rl.algorithms import PPO
from engineai_rl_lab.tasks.locomotion.amp.algorithms.amp import AMP
from .loader import SkillMatchedDataLoader,SAMPLER_VERSION
from .observations import pack_history,LAYOUT


class PM01RunTurnV2AMP(AMP):
    def __init__(self,*args,data_loader=None,reference_checkpoint,reference_loss_coef=.05,**kwargs):
        super().__init__(*args,data_loader=SkillMatchedDataLoader(data_loader,kwargs['step_dt']),**kwargs)
        self.reference_loss_coef=float(reference_loss_coef)
        if not 0<=self.reference_loss_coef<=1:raise ValueError('Invalid reference loss coefficient.')
        checkpoint=Path(reference_checkpoint).resolve()
        def file_digest(path):
            h=hashlib.sha256()
            with Path(path).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            return h.hexdigest()
        self.reference_digest=file_digest(checkpoint)
        contents='\n'.join(file_digest(p) for p in self.data_loader.loaded_motion_paths)
        self.expert_digest=hashlib.sha256(contents.encode()).hexdigest()
        state=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
        self.reference_actor=deepcopy(self.actor).eval()
        self.reference_actor.load_state_dict(state['actor_state_dict'],strict=True)
        for parameter in self.reference_actor.parameters():parameter.requires_grad_(False)
        self._last_sample_coverage={}

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        result.update(input_layout=LAYOUT,expert_sampler=SAMPLER_VERSION,expert_complete_history_only=True,
            reference_policy_sha256=self.reference_digest,reference_loss_coef=self.reference_loss_coef,
            terminal_history='pre_reset_v2',history_warmup_mask=True,expert_content_sha256=self.expert_digest,
            control_step_dt=self.step_dt,expert_fps=self.data_loader.fps.cpu().tolist(),
            command_scale=self.data_loader.command_scale.cpu().tolist(),
            command_tolerance=self.data_loader.command_tolerance.cpu().tolist())
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        if load_amp:
            saved=state.get('amp_state',{}).get('metadata',{})
            current=self._checkpoint_metadata()
            if saved!=current:
                raise ValueError('v2 AMP state/layout/sampler/reference mismatch. Do not resume v1; warm start the frozen straight policy.')
            if 'run_turn_reference' not in state:raise ValueError('Missing frozen reference state.')
        # RSL-RL updates normalization during inference-mode rollout collection.
        # Its replacement _std buffer can become an inference tensor; restoring
        # it in-process must not require wrapping optimizer state in that mode.
        with torch.inference_mode(False),torch.no_grad():
            for model in [self.actor,self.critic,self.discriminator,self.reference_actor]:
                for module in model.modules():
                    for name,buffer in list(module._buffers.items()):
                        if buffer is not None and torch.is_inference(buffer):
                            module._buffers[name]=buffer.detach().clone()
        result=super().load(state,load_cfg,strict)
        if load_amp:self.reference_actor.load_state_dict(state['run_turn_reference'],strict=True)
        return result

    def save(self):
        result=super().save();result['run_turn_reference']=self.reference_actor.state_dict()
        return result

    def policy_regularization_loss(self,obs):
        straight=obs['policy_command'][:,2].abs()<=.05
        valid=obs['amp_valid'].squeeze(-1)>.5
        mask=straight & valid
        if not mask.any():return None
        with torch.no_grad():target=self.reference_actor(obs[mask])
        current=self.actor(obs[mask])
        return self.reference_loss_coef*(current-target).square().mean()

    def process_env_step(self,obs,rewards,dones,extras):
        history=obs[self.amp_obs_group]
        condition=obs[self.amp_condition_group]
        valid=obs['amp_valid'].squeeze(-1)>.5
        done=dones.bool()
        terminal=extras.get('terminal_obs',{})
        if done.any():
            history=history.clone();condition=condition.clone();valid=valid.clone()
            if all(k in terminal for k in ['disc','amp_command','amp_valid']):
                history[done]=terminal['disc'][done]
                condition[done]=terminal['amp_command'][done]
                valid[done]=terminal['amp_valid'][done,0]>.5
            else:
                # Never assign the newly reset state's style reward to a fall.
                valid[done]=False
        inputs=pack_history(history,condition)
        supported=self.data_loader.condition_support_mask(condition)
        eligible=valid & supported
        was_training=self.discriminator.training;self.discriminator.eval()
        with torch.no_grad():
            style=self.step_dt*self.style_reward_scale*self._style_reward_from_score(self.discriminator(inputs))
            style=style*eligible
        self.discriminator.train(was_training)
        # The task coefficient is fixed during warmup/unsupported conditions;
        # resetting cannot double the task reward by disabling AMP.
        total=self.task_style_lerp*rewards+(1-self.task_style_lerp)*style
        PPO.process_env_step(self,obs,total,dones,extras)
        if 'log' in extras:
            extras['log'].update({'Step_Reward/style_reward':style.mean(),
                'Step_Reward/task_reward':rewards.mean(),'AMP/eligible_fraction':eligible.float().mean(),
                'AMP/expert_supported_fraction':supported.float().mean()})

    def _collect_rollout_disc_obs(self):
        history=self.storage.observations[self.amp_obs_group].flatten(0,1)
        condition=self.storage.observations[self.amp_condition_group].flatten(0,1)
        valid=self.storage.observations['amp_valid'].flatten(0,1).squeeze(-1)>.5
        keep=valid & self.data_loader.condition_support_mask(condition)
        return pack_history(history[keep],condition[keep])

    @staticmethod
    def construct_algorithm(obs,env,cfg,device):
        if obs['disc'].ndim!=3 or tuple(obs['disc'].shape[1:])!=(10,55):
            raise ValueError('v2 requires online [N,10,55] history; check environment registration.')
        return AMP.construct_algorithm(obs,env,cfg,device)
