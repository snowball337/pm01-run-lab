"""New-skill PPO with frozen accepted run/stand teachers and run-only AMP."""
from copy import deepcopy
from pathlib import Path
import hashlib
import torch
from rsl_rl.algorithms import PPO
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.algorithm import PM01StandAMP,tensor_state_equal
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.observations import pack_history


class PM01StopAMP(PM01StandAMP):
    def __init__(self,*args,stopping_stand_teacher_checkpoint,stopping_stand_anchor_coef=2.,stopping_run_anchor_coef=20.,**kwargs):
        super().__init__(*args,**kwargs)
        source=Path(stopping_stand_teacher_checkpoint)
        self.stop_parent_digest=hashlib.sha256(source.read_bytes()).hexdigest()
        state=torch.load(source,map_location='cpu',mmap=True,weights_only=False)
        self.stopping_stand_anchor_coef=float(stopping_stand_anchor_coef)
        self.stopping_run_anchor_coef=float(stopping_run_anchor_coef)
        self.standing_teacher=deepcopy(self.actor).eval()
        self.standing_teacher.load_state_dict(state['actor_state_dict'],strict=True)
        for p in self.standing_teacher.parameters():p.requires_grad_(False)
        self._stop_parent=state

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'stop_parent_digest'):
            result.update(stopping_version='gentle_stop_v1',stopping_stand_parent_sha256=self.stop_parent_digest,
                stopping_stand_anchor_coef=self.stopping_stand_anchor_coef,stopping_run_anchor_coef=self.stopping_run_anchor_coef,
                stopping_pg='stand_or_deceleration_only',stopping_style='all_stop_profiles_excluded',
                stopping_regularization='run_and_settled_stand_teachers_replaces_zero_action_prior')
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{})
        if load_amp and 'stopping_version' not in saved:
            parent=self._stop_parent
            if saved!=parent['amp_state']['metadata'] or state['amp_state']['policy_iteration']!=parent['amp_state']['policy_iteration']:
                raise ValueError('Stopping requires the explicitly accepted standing parent')
            for key in ['actor_state_dict','critic_state_dict']:
                if not tensor_state_equal(state[key],parent[key]):raise ValueError('Unexpected stop parent '+key)
            if not tensor_state_equal(state['amp_state']['discriminator_state_dict'],parent['amp_state']['discriminator_state_dict']):
                raise ValueError('Unexpected stop parent discriminator')
            state=dict(state);state['amp_state']=dict(state['amp_state'])
            state['amp_state']['metadata']=self._checkpoint_metadata()
            state['stopping_stand_teacher']=self.standing_teacher.state_dict()
            print('[STOP] Explicit objective migration; PPO/AMP, teacher and normalization states retained',flush=True)
        with torch.inference_mode(False),torch.no_grad():
            for module in self.standing_teacher.modules():
                for name,buffer in list(module._buffers.items()):
                    if buffer is not None and torch.is_inference(buffer):module._buffers[name]=buffer.detach().clone()
        result=super().load(state,load_cfg,strict)
        if load_amp:
            if 'stopping_stand_teacher' not in state:raise ValueError('Missing standing teacher')
            self.standing_teacher.load_state_dict(state['stopping_stand_teacher'],strict=True)
        return result

    def save(self):
        state=super().save();state['stopping_stand_teacher']=self.standing_teacher.state_dict()
        return state

    def process_env_step(self,obs,rewards,dones,extras):
        context=obs['locomotion_context'];is_stop=context[:,0]>.5
        modified=obs.clone(recurse=False)
        modified['amp_valid']=obs['amp_valid']*(~is_stop[:,None])
        extras=dict(extras)
        if 'terminal_obs' in extras:
            terminal=dict(extras['terminal_obs'])
            terminal['amp_valid']=terminal['amp_valid']*(~is_stop[:,None])
            extras['terminal_obs']=terminal
        super().process_env_step(modified,rewards,dones,extras)
        if 'log' in extras:
            extras['log']['Stop/profile_fraction']=is_stop.float().mean()
            extras['log']['Stop/deceleration_fraction']=context[:,1].mean()
            done=dones.bool();timeouts=extras.get('time_outs',torch.zeros_like(done)).bool()
            running=(~is_stop)&(obs['policy_command'].norm(dim=1)>1e-4)
            extras['log']['Stand/running_done_count']=(done&running).sum().float()
            extras['log']['Stand/running_fall_count']=(done&running&~timeouts).sum().float()
            extras['log']['Stop/done_count']=(done&is_stop).sum().float()
            extras['log']['Stop/fall_count']=(done&is_stop&~timeouts).sum().float()

    def _collect_rollout_disc_obs(self):
        obs=self.storage.observations
        history=obs[self.amp_obs_group].flatten(0,1)
        command=obs[self.amp_condition_group].flatten(0,1)
        valid=obs['amp_valid'].flatten(0,1).squeeze(-1)>.5
        keep=valid & (obs['locomotion_context'].flatten(0,1)[:,0]<.5) & self.data_loader.condition_support_mask(command)
        return pack_history(history[keep],command[keep])

    def policy_regularization_loss(self,obs):
        cmd=obs['policy_command'];ctx=obs['locomotion_context']
        valid=obs['amp_valid'].squeeze(-1)>.5
        # The steady-run branch is unchanged; initial stop-profile hold is also rehearsed.
        run=(cmd[:,0]>=2.09)&(ctx[:,1]<.5)&valid
        physical_speed=obs['disc'][:,-1,49:51].norm(dim=1)
        stand=(cmd.norm(dim=1)<=1e-4)&(ctx[:,2]>=2.)&(ctx[:,3]<.12)&(physical_speed<.05)&valid
        loss=None
        for name,mask,teacher,coef in [('run_teacher_action_mse',run,self.running_teacher,self.stopping_run_anchor_coef),
                                      ('stand_teacher_action_mse',stand,self.standing_teacher,self.stopping_stand_anchor_coef)]:
            if mask.any():
                with torch.no_grad():target=teacher(obs[mask])
                error=(self.actor(obs[mask])-target).square().mean()
                loss=coef*error if loss is None else loss+coef*error
                self._last_standing_losses[name]=float(error.detach())
        return loss

    def compute_returns(self,obs):
        PPO.compute_returns(self,obs)
        cmd=self.storage.observations['policy_command'];ctx=self.storage.observations['locomotion_context']
        mask=(cmd.norm(dim=-1)<=1e-4)|(ctx[...,1]>.5)
        advantage=self.storage.advantages
        if mask.any():
            selected=advantage[mask]
            advantage[mask]=(selected-selected.mean())/(selected.std(unbiased=False)+1e-8)
        advantage[~mask]=0.
        self._last_learning_fraction=float(mask.float().mean())
