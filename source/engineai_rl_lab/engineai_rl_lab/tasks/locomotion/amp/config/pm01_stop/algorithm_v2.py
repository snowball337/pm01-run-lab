"""Bounded finetuning exploration; PPO updates only the genuinely new stop skill."""
import torch
from rsl_rl.algorithms import PPO
from .algorithm import PM01StopAMP


class PM01StopV2AMP(PM01StopAMP):
    def __init__(self,*args,stopping_exploration_std_max=.15,**kwargs):
        super().__init__(*args,**kwargs)
        self.stopping_exploration_std_max=float(stopping_exploration_std_max)

    def _checkpoint_metadata(self):
        result=super()._checkpoint_metadata()
        if hasattr(self,'stopping_exploration_std_max'):
            result.update(stopping_version='gentle_stop_v2',stopping_pg='stop_profiles_only_deceleration_and_zero',
                stopping_exploration_std_max=self.stopping_exploration_std_max,
                stopping_exploration='explicit_std_cap_and_freeze_after_parent_load_mean_unchanged',
                stopping_reward_version='posture_below_0.8mps_anchor_after_2s_vx_l2_v2')
        return result

    def load(self,state,load_cfg,strict):
        result=super().load(state,load_cfg,strict)
        if load_cfg is None or load_cfg.get('amp',False):
            distribution=self.actor.distribution
            if distribution.std_type!='scalar':raise ValueError('Stopping v2 expects scalar std parametrization')
            with torch.no_grad():distribution.std_param.clamp_(max=self.stopping_exploration_std_max)
            distribution.std_param.requires_grad_(False)
            print('[STOP v2] Explicit exploration std cap/freeze; actor mean, critic, AMP and optimizer moments preserved',flush=True)
        return result

    def policy_regularization_loss(self,obs):
        cmd=obs['policy_command'];ctx=obs['locomotion_context']
        valid=obs['amp_valid'].squeeze(-1)>.5
        run=(cmd[:,0]>=2.09)&(ctx[:,1]<.5)&valid
        is_stop=ctx[:,0]>.5
        settled=(ctx[:,2]>=2.)&(ctx[:,3]<.12)&(obs['disc'][:,-1,49:51].norm(dim=1)<.05)
        stand=(cmd.norm(dim=1)<=1e-4)&((~is_stop)|settled)&valid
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
        mask=(ctx[...,0]>.5)&((cmd.norm(dim=-1)<=1e-4)|(ctx[...,1]>.5))
        advantage=self.storage.advantages
        if mask.any():
            selected=advantage[mask]
            advantage[mask]=(selected-selected.mean())/(selected.std(unbiased=False)+1e-8)
        advantage[~mask]=0.
        self._last_learning_fraction=float(mask.float().mean())
