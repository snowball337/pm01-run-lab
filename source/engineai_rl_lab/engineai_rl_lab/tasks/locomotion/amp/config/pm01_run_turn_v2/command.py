"""Add geometry and completed-stride arm diagnostics to the existing command."""
import torch
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.command import (
    PM01RunTurnVelocityCommand,PM01RunTurnVelocityCommandCfg)
from .rewards import feet_in_body_frame


class PM01RunTurnV2Command(PM01RunTurnVelocityCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._foot_reversed_count=torch.zeros(self.num_envs,device=self.device)
        self._foot_close_count=torch.zeros_like(self._foot_reversed_count)
        self._cycle_min=torch.full((self.num_envs,4),torch.inf,device=self.device)
        self._cycle_max=torch.full_like(self._cycle_min,-torch.inf)
        self._cycle_sum=torch.zeros_like(self._cycle_min)
        self._cycle_count=torch.zeros(self.num_envs,device=self.device)
        self._cycle_time=torch.zeros_like(self._cycle_count)
        self._cycle_started=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self._cycle_valid=torch.zeros_like(self._cycle_started)
        self._cycle_command=torch.zeros(self.num_envs,device=self.device)
        for name in ['feet_order_reversal_fraction','feet_too_close_fraction','feet_lateral_separation_min','valid_arm_cycles',
                     'left_shoulder_pitch_cycle_excursion_mean','right_shoulder_pitch_cycle_excursion_mean',
                     'left_elbow_pitch_cycle_excursion_mean','right_elbow_pitch_cycle_excursion_mean']:
            self.metrics[name]=torch.zeros(self.num_envs,device=self.device)
        self.metrics['feet_lateral_separation_min'].fill_(torch.inf)

    def _update_metrics(self):
        super()._update_metrics()
        feet=feet_in_body_frame(self._env)
        gap=feet[:,0,1]-feet[:,1,1]
        self._foot_reversed_count+=(gap<0)
        self._foot_close_count+=(gap<.03)
        self.metrics['feet_lateral_separation_min']=torch.minimum(self.metrics['feet_lateral_separation_min'],gap)
        ids=list(self._shoulder_pitch_joint_ids)+list(self._additional_arm_joint_ids['elbow_pitch'])
        q=self.robot.data.joint_pos[:,ids]
        self._cycle_min=torch.minimum(self._cycle_min,q)
        self._cycle_max=torch.maximum(self._cycle_max,q)
        self._cycle_time+=self._env.step_dt
        stable=(self.robot.data.root_lin_vel_b[:,0]>1.5) & (self.robot.data.projected_gravity_b[:,2]<-.85)
        self._cycle_valid &= stable & ((self.vel_command_b[:,2]-self._cycle_command).abs()<.1)
        landing=self._contact_sensor.compute_first_contact(self._env.step_dt)[:,self._foot_body_ids[0]]
        complete=landing & self._cycle_started & self._cycle_valid & (self._cycle_time>.25) & (self._cycle_time<1.2)
        self._cycle_sum[complete]+=self._cycle_max[complete]-self._cycle_min[complete]
        self._cycle_count+=complete
        self._cycle_started[landing]=True
        self._cycle_valid[landing]=stable[landing]
        self._cycle_command[landing]=self.vel_command_b[landing,2]
        self._cycle_min[landing]=q[landing];self._cycle_max[landing]=q[landing]
        self._cycle_time[landing]=0.

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        steps=self._metric_step_count[env_ids].clamp_min(1.)
        self.metrics['feet_order_reversal_fraction'][env_ids]=self._foot_reversed_count[env_ids]/steps
        self.metrics['feet_too_close_fraction'][env_ids]=self._foot_close_count[env_ids]/steps
        self.metrics['feet_lateral_separation_min'][env_ids]=torch.nan_to_num(
            self.metrics['feet_lateral_separation_min'][env_ids],posinf=0.)
        for i,name in enumerate(['left_shoulder_pitch','right_shoulder_pitch','left_elbow_pitch','right_elbow_pitch']):
            self.metrics[name+'_cycle_excursion_mean'][env_ids]=self._cycle_sum[env_ids,i]/self._cycle_count[env_ids].clamp_min(1.)
        self.metrics['valid_arm_cycles'][env_ids]=self._cycle_count[env_ids]
        extra=super().reset(env_ids)
        for x in [self._foot_reversed_count,self._foot_close_count,self._cycle_sum,self._cycle_count,self._cycle_time]:x[env_ids]=0.
        self._cycle_started[env_ids]=False;self._cycle_valid[env_ids]=False
        self._cycle_min[env_ids]=torch.inf;self._cycle_max[env_ids]=-torch.inf
        self.metrics['feet_lateral_separation_min'][env_ids]=torch.inf
        return extra


@configclass
class PM01RunTurnV2CommandCfg(PM01RunTurnVelocityCommandCfg):
    class_type=PM01RunTurnV2Command
    minimum_turn_rate:float=.35
    initial_yaw_limit:float=.6
    final_yaw_limit:float=.6
