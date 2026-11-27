"""Migrate complete selected state, including original legacy teacher functions."""
from pathlib import Path
import hashlib,torch,math
from .algorithm_v28 import PM01PhaseCaptureAMP
from .algorithm_v23 import state_equal
from .gated_model_v29 import VELOCITY_KEYS

class PM01EstimatedMotionAMP(PM01PhaseCaptureAMP):
    def __init__(self,*args,velocity_gate_parent_checkpoint,**kwargs):
        schema=torch.load(kwargs['capture_rsi_path'],map_location='cpu',weights_only=False,mmap=True)['observation_terms']['critic']
        offset=0;self._velocity_critic_offset=None
        for name,shape in schema:
            if name=='base_lin_vel':self._velocity_critic_offset=offset
            offset+=math.prod(shape)
        if offset!=1132 or self._velocity_critic_offset is None:raise ValueError('Velocity diagnostic critic layout changed')
        super().__init__(*args,**kwargs)
        self.velocity_gate_parent_sha=hashlib.sha256(Path(velocity_gate_parent_checkpoint).read_bytes()).hexdigest()
        self.velocity_gate_parent=torch.load(velocity_gate_parent_checkpoint,map_location='cpu',weights_only=False,mmap=True)
        # All frozen ancestors' teachers have already been constructed in old
        # mode. Enable the estimator for the primary actor only.
        self.actor._velocity_gate_enabled.fill_(True);self.actor._velocity_mode=True

    def _checkpoint_metadata(self):
        m=super()._checkpoint_metadata()
        if hasattr(self,'velocity_gate_parent_sha'):
            m.update(stopping_version='observation_estimated_motion_gate_v29',velocity_gate_parent_sha256=self.velocity_gate_parent_sha,
                velocity_estimator_sha256=self.actor.velocity_estimator_sha256,
                velocity_gate='max(original_gate,0.15*clamp((estimated_body_xy_speed-0.03)/0.1,0,1)*low_command_gate)',
                velocity_inputs='existing1129_policy_only;frozen_noise_augmented_mirror_equivariant_linear_estimator;no_privileged_inference',
                velocity_state_migration='old_actor_networks_critic_Adam_AMP_unchanged;frozen_buffers_added;legacy_teachers_keep_old_gate',
                velocity_mean_change='intentional_only_where_new_motion_gate_exceeds_original;initial_mean_not_claimed_identical',
                velocity_variance='original_statewise_sigma_exact;cap0.15<0.5_and_raw_sigma<=0.01_make_existing0.005_floor_dominate_modified_states',
                velocity_trust='actual_estimated_gate_used_in_actor_delta_KL;old_numeric_budgets_retained')
        return m

    def load(self,state,load_cfg,strict):
        load_amp=load_cfg is None or load_cfg.get('amp',False)
        if load_amp and state.get('amp_state',{}).get('metadata',{}).get('stopping_version')=='delay_coherent_capture_rsi_v26':
            for key in ['actor_state_dict','critic_state_dict','optimizer_state_dict','amp_state']:
                if not state_equal(state[key],self.velocity_gate_parent[key]):raise ValueError('Estimated gate migration requires exact selected v26 source: '+key)
            incoming=dict(state);incoming['actor_state_dict']=dict(state['actor_state_dict'])
            for key in VELOCITY_KEYS:incoming['actor_state_dict'][key]=getattr(self.actor,key).detach().clone()
            incoming['amp_state']=dict(state['amp_state']);incoming['amp_state']['metadata']=self._checkpoint_metadata();state=incoming
            print('[STOP v29] Exact old networks/critic/Adam/AMP; frozen observation-only velocity buffers added; mild estimated-motion gate enabled only for primary actor; objective-phase-coherent RSI retained',flush=True)
        result=super().load(state,load_cfg,strict)
        if load_amp and not self.actor._velocity_mode:raise ValueError('Primary estimated-motion actor was not enabled on full resume')
        return result

    @torch.no_grad()
    def _start_trust(self,active_raw):
        self._trust_running=True;self._trust_authority=len(active_raw)>0;self._trust_locked=False
        self._trust_max_mean=0.;self._trust_max_sample=0.;self._trust_backtracks=0;self._trust_rejections=0;self._trust_skipped=0
        if not self._trust_authority:return
        active=active_raw[torch.randperm(len(active_raw),device=self.device)[:1536]]
        capture=self._capture_x[torch.randint(len(self._capture_x),(256,),device=self.device)]
        static=self._static_x[torch.randint(len(self._static_x),(256,),device=self.device)]
        raw=torch.cat([active,capture,static]);self._trust_z=self.actor.obs_normalizer(raw).detach()
        self._trust_gate=self.actor.control_gate(raw);self._trust_std=self.actor.action_std(raw)
        self._trust_old=self._delta().clone();self._trust_previous=[p.detach().clone() for p in self.actor.skill_mlp.parameters()]

    def process_env_step(self,obs,rewards,dones,extras):
        super().process_env_step(obs,rewards,dones,extras)
        if 'log' not in extras:return
        with torch.no_grad():
            raw=obs['policy'];keep=(raw[:,1125]<.2)&~dones.bool()
            if not keep.any():return
            predicted=((raw-self.actor._velocity_mean)/self.actor._velocity_std).clamp(-10,10)@self.actor._velocity_weight+self.actor._velocity_bias
            actual=obs['critic'][:,self._velocity_critic_offset:self._velocity_critic_offset+2]
            error=(predicted-actual).abs()
            from .gated_model_v14 import balance_gate
            gate=self.actor.control_gate(raw);original=balance_gate(raw)
            extras['log'].update({'Velocity/low_command_vx_estimate_mae':error[keep,0].mean(),
                'Velocity/low_command_vy_estimate_mae':error[keep,1].mean(),
                'Velocity/low_command_motion_gate_activation_fraction':(gate[keep]>original[keep]+1.e-6).float().mean()})
