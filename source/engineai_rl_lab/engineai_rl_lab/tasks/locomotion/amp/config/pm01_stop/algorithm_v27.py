"""Give the critic existing stop context; actor/SDK input stays1129."""
from pathlib import Path
import hashlib,torch
from .algorithm_v26 import PM01DelayCaptureAMP
from .algorithm_v23 import state_equal
from .critic_context_migration import expand_critic_and_adam,CONTEXT_STD

class PM01ContextCriticAMP(PM01DelayCaptureAMP):
    def __init__(self,*args,critic_context_parent_checkpoint,**kwargs):
        super().__init__(*args,**kwargs)
        self.critic_context_parent_sha=hashlib.sha256(Path(critic_context_parent_checkpoint).read_bytes()).hexdigest()
        self.critic_context_parent=torch.load(critic_context_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)
        if self.actor.obs_dim!=1129 or self.critic.obs_dim!=1136:raise ValueError('Context critic expects unchanged1129 actor and1136 training critic')
        if self.critic.obs_groups!=['critic','locomotion_context']:raise ValueError('Unexpected critic context order')

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'critic_context_parent_sha'):
            m.update(stopping_version='existing_stop_context_critic_v27',critic_context_parent_sha256=self.critic_context_parent_sha,
                stopping_critic_input='old1132_critic_plus_existing4_locomotion_context;actor1129_unchanged',
                stopping_critic_context='stop_profile_flag,decelerating_flag,zero_command_age_s,selected_pose_RMS',
                stopping_critic_context_std=list(CONTEXT_STD),
                stopping_critic_migration='old_critic_and_norm_prefix_exact;first_linear_extra4_columns_zero;old_Adam_prefix_and_step_preserved;new_moment_columns_zero',
                stopping_objective_update='same_rewards_gamma_GAE_rollout_LR_actor_and_AMP;critic_context_only')
        return m

    def load(self,state,load_cfg,strict):
        if (load_cfg is None or load_cfg.get('amp',False)) and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='delay_coherent_capture_rsi_v26':
            p=self.critic_context_parent
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],p[key]):raise ValueError('Context expansion requires selected complete v26 checkpoint: '+key)
            critic,optimizer=expand_critic_and_adam(state)
            state=dict(state);state['critic_state_dict']=critic;state['optimizer_state_dict']=optimizer
            state['amp_state']=dict(state['amp_state']);state['amp_state']['metadata']=self._checkpoint_metadata()
            print('[STOP v27] Actor, AMP, replay and counters unchanged; critic1132->1136 with zero input columns, explicit context scales and preserved old Adam columns',flush=True)
        return super().load(state,load_cfg,strict)
