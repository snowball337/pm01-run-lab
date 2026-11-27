"""Low-speed capture curriculum with replay of both accepted running and v3 prefix."""
from pathlib import Path
import hashlib,torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from .algorithm_v4 import PM01StopV4AMP
from .algorithm_v2 import PM01StopV2AMP


class PM01StopV5AMP(PM01StopV4AMP):
    def __init__(self,*args,stopping_braking_prefix,stopping_rsi_states,stopping_braking_prefix_coef=10.,stopping_low_walk_replay=None,stopping_low_walk_rehearsal_coef=2.,stopping_rsi_recovery_replay=None,stopping_rsi_recovery_coef=2.,**kwargs):
        super().__init__(*args,**kwargs)
        self.prefix_coef=float(stopping_braking_prefix_coef)
        self.prefix_sha=hashlib.sha256(Path(stopping_braking_prefix).read_bytes()).hexdigest()
        self.rsi_sha=hashlib.sha256(Path(stopping_rsi_states).read_bytes()).hexdigest()
        data=torch.load(stopping_braking_prefix,map_location='cpu',mmap=True,weights_only=False)
        keep=~data['heldout']
        self._prefix_x=data['policy_observations'][keep].to(self.device)
        self._prefix_y=data['target_actions'][keep].to(self.device)
        if stopping_low_walk_replay is None:raise ValueError('Missing qualified low-walk replay')
        low=torch.load(stopping_low_walk_replay,map_location='cpu',mmap=True,weights_only=False)
        self.low_walk_sha=hashlib.sha256(Path(stopping_low_walk_replay).read_bytes()).hexdigest()
        self.low_coef=float(stopping_low_walk_rehearsal_coef)
        keep=~low['heldout']
        self._low_x=low['policy'][keep].clone().to(self.device)
        self._low_x[:,1125]=low['physical_command_vx'][keep].to(self.device)
        self._low_y=low['target_actions'][keep].to(self.device)
        if stopping_rsi_recovery_replay is None:raise ValueError('Missing qualified RSI recovery replay')
        recovery=torch.load(stopping_rsi_recovery_replay,map_location='cpu',mmap=True,weights_only=False)
        self.recovery_sha=hashlib.sha256(Path(stopping_rsi_recovery_replay).read_bytes()).hexdigest()
        self.recovery_coef=float(stopping_rsi_recovery_coef)
        keep=~recovery['heldout']
        self._recovery_x=recovery['policy_observations'][keep].to(self.device)
        self._recovery_y=recovery['target_actions'][keep].to(self.device)

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'rsi_sha'):
            result.update(stopping_version='low_tail_curriculum_v5',stopping_braking_prefix_sha256=self.prefix_sha,
                stopping_rsi_sha256=self.rsi_sha,stopping_braking_prefix_coef=self.prefix_coef,
                stopping_pg='all_tail_profile_steps_including_initial_recovery_hold',
                stopping_reward_version='v4_rewards_low_tail_RSI_no_walking_action_imitation_v5')
        if hasattr(self,'low_walk_sha'):result.update(stopping_low_walk_replay_sha256=self.low_walk_sha,stopping_low_walk_rehearsal_coef=self.low_coef,stopping_low_walk_condition='realized_per_environment_forward_velocity_mean_original_commands_preserved')
        if hasattr(self,'recovery_sha'):result.update(stopping_rsi_recovery_sha256=self.recovery_sha,stopping_rsi_recovery_coef=self.recovery_coef)
        return result

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        saved=state.get('amp_state',{}).get('metadata',{});current=self._checkpoint_metadata()
        allowed={'stopping_rsi_recovery_sha256','stopping_rsi_recovery_coef'}
        if load_amp and saved.get('stopping_version')=='low_tail_curriculum_v5' and not (set(saved)&allowed):
            changed={key for key in set(saved)|set(current) if saved.get(key)!=current.get(key)}
            if changed==allowed:
                state=dict(state);state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=current
                print('[STOP v5] Explicit addition of qualified reset-recovery replay, all training state retained',flush=True)
        return super().load(state,load_cfg,strict)

    def policy_regularization_loss(self,obs):
        # Do not imitate the walking actor on states it was never qualified for.
        loss=PM01StopV2AMP.policy_regularization_loss(self,obs)
        early=self._rehearsal_early[torch.randint(len(self._rehearsal_early),(128,),device=self.device)]
        ids=torch.cat([early,torch.randint(len(self._rehearsal_x),(128,),device=self.device)])
        for name,x,y,coef in [('accepted_run_rehearsal_mse',self._rehearsal_x[ids],self._rehearsal_y[ids],self.rehearsal_coef),
                            ('braking_prefix_rehearsal_mse',None,None,self.prefix_coef)]:
            if x is None:
                take=torch.randint(len(self._prefix_x),(256,),device=self.device)
                x=self._prefix_x[take];y=self._prefix_y[take]
            error=((self.actor(TensorDict({'policy':x},batch_size=[len(x)]))-y).square()*self._rehearsal_joint_weight).mean()
            term=coef*error;loss=term if loss is None else loss+term
            self._last_standing_losses[name]=float(error.detach())
        take=torch.randint(len(self._low_x),(256,),device=self.device)
        error=((self.actor(TensorDict({'policy':self._low_x[take]},batch_size=[len(take)]))-self._low_y[take]).square()*self._rehearsal_joint_weight).mean()
        term=self.low_coef*error;loss=term if loss is None else loss+term
        self._last_standing_losses['realized_low_walk_rehearsal_mse']=float(error.detach())
        take=torch.randint(len(self._recovery_x),(256,),device=self.device)
        error=((self.actor(TensorDict({'policy':self._recovery_x[take]},batch_size=[len(take)]))-self._recovery_y[take]).square()*self._rehearsal_joint_weight).mean()
        term=self.recovery_coef*error;loss=term if loss is None else loss+term
        self._last_standing_losses['rsi_recovery_rehearsal_mse']=float(error.detach())
        return loss

    def compute_returns(self,obs):
        PPO.compute_returns(self,obs)
        mask=self.storage.observations['locomotion_context'][...,0]>.5
        advantage=self.storage.advantages
        if mask.any():
            selected=advantage[mask]
            advantage[mask]=(selected-selected.mean())/(selected.std(unbiased=False)+1e-8)
        advantage[~mask]=0.
        self._last_learning_fraction=float(mask.float().mean())
