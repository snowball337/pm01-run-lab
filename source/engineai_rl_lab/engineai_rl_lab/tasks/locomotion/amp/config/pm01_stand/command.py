"""Fixed stand/run assignments for foundation training; no start/stop switches yet."""
import torch
from isaaclab.utils import configclass
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn_v2.command import PM01RunTurnV2Command,PM01RunTurnV2CommandCfg
from .pose import TARGET_POSE


class PM01StandCommand(PM01RunTurnV2Command):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        if not 0<=cfg.standing_fraction<=1:raise ValueError('Invalid standing fraction')
        self.stand_training_mask=torch.arange(self.num_envs,device=self.device)<round(self.num_envs*cfg.standing_fraction)
        self.stand_joint_ids,_=self.robot.find_joints(list(TARGET_POSE),preserve_order=True)
        self.stand_target=self.robot.data.default_joint_pos.clone()
        expected=self.stand_target.new_tensor(list(TARGET_POSE.values()))
        if not torch.allclose(self.stand_target[0,self.stand_joint_ids],expected,atol=1e-7):
            raise ValueError('Selected standing pose no longer equals repository nominal pose')
        self._stand_origin=torch.zeros(self.num_envs,2,device=self.device)
        self._stand_origin_ready=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self._stand_count=torch.zeros(self.num_envs,device=self.device)
        self._stand_sums=torch.zeros(self.num_envs,5,device=self.device)
        for name in self.stand_metric_names:self.metrics[name]=torch.zeros(self.num_envs,device=self.device)

    stand_metric_names=('stand_horizontal_speed_mean','stand_pose_rms_mean','stand_joint_speed_rms_mean',
                       'stand_height_mean','stand_both_feet_contact_fraction','stand_xy_drift_max')

    @property
    def standing_mask(self):
        return self.vel_command_b.norm(dim=1)<=1e-4

    def _force_assigned_stand(self,env_ids=None):
        if not hasattr(self,'stand_training_mask'):return
        if env_ids is None:ids=self.stand_training_mask.nonzero().flatten()
        else:
            ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
            ids=ids[self.stand_training_mask[ids]]
        self.target_command[ids]=0.
        self.vel_command_b[ids]=0.
        self.is_standing_env[ids]=True

    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        self._force_assigned_stand(env_ids)

    def _update_command(self):
        super()._update_command()
        self._force_assigned_stand()

    def _update_metrics(self):
        super()._update_metrics()
        if not hasattr(self,'_stand_count'):return
        mask=self.standing_mask
        fresh=mask & ~self._stand_origin_ready
        self._stand_origin[fresh]=self.robot.data.root_pos_w[fresh,:2]
        self._stand_origin_ready[fresh]=True
        ids=self.stand_joint_ids
        pose=(self.robot.data.joint_pos[:,ids]-self.stand_target[:,ids]).square().mean(1).sqrt()
        qvel=self.robot.data.joint_vel[:,ids].square().mean(1).sqrt()
        speed=self.robot.data.root_lin_vel_b[:,:2].norm(dim=1)
        height=self.robot.data.root_pos_w[:,2]-self._env.scene.env_origins[:,2]
        contact=(self._contact_sensor.data.net_forces_w[:,self._foot_body_ids].norm(dim=-1)>5.).all(1).float()
        self._stand_sums+=torch.stack([speed,pose,qvel,height,contact],1)*mask[:,None]
        self._stand_count+=mask
        drift=(self.robot.data.root_pos_w[:,:2]-self._stand_origin).norm(dim=1)*mask
        self.metrics['stand_xy_drift_max']=torch.maximum(self.metrics['stand_xy_drift_max'],drift)

    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        active=env_ids[self._stand_count[env_ids]>0]
        for i,name in enumerate(self.stand_metric_names[:-1]):
            self.metrics[name][env_ids]=self._stand_sums[env_ids,i]/self._stand_count[env_ids].clamp_min(1.)
        selected={name:float(self.metrics[name][active].mean()) for name in self.stand_metric_names} if len(active) else {}
        extra=super().reset(env_ids)
        # Do not dilute standing metrics with zero-valued running episodes.
        for name in self.stand_metric_names:extra.pop(name,None)
        extra.update(selected)
        self._stand_sums[env_ids]=0.;self._stand_count[env_ids]=0.
        self._stand_origin_ready[env_ids]=False
        return extra


@configclass
class PM01StandCommandCfg(PM01RunTurnV2CommandCfg):
    class_type=PM01StandCommand
    standing_fraction:float=.5
