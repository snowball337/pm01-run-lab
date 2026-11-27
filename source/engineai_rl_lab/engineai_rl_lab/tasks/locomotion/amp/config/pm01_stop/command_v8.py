"""Capture the actual incoming course without changing policy command/heading inputs."""
import torch
from .command import PM01StopCommand
class PM01CaptureCommand(PM01StopCommand):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._incoming_window=max(1,round(1./env.step_dt));self._incoming_index=0
        self._incoming_velocity=torch.zeros(self.num_envs,self._incoming_window,2,device=self.device)
        self._incoming_yaw=torch.zeros_like(self._incoming_velocity)
        self.stop_reference_course=torch.zeros(self.num_envs,device=self.device)
        self.stop_reference_heading=torch.zeros_like(self.stop_reference_course)
        self._stop_reference_ready=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
    def _update_command(self):
        holding=self.stop_profile_mask&(self.stop_elapsed<self.stop_hold)
        yaw=self._yaw_from_quat_wxyz(self.robot.data.root_quat_w)
        self._incoming_velocity[holding,self._incoming_index]=self.robot.data.root_lin_vel_w[holding,:2]
        self._incoming_yaw[holding,self._incoming_index]=torch.stack([torch.cos(yaw[holding]),torch.sin(yaw[holding])],1)
        fresh=self.stop_profile_mask&~self._stop_reference_ready&(self.stop_elapsed>=self.stop_hold)
        if fresh.any():
            velocity=self._incoming_velocity[fresh].mean(1);rotation=self._incoming_yaw[fresh].mean(1)
            self.stop_reference_course[fresh]=torch.atan2(velocity[:,1],velocity[:,0])
            self.stop_reference_heading[fresh]=torch.atan2(rotation[:,1],rotation[:,0])
            self._stop_reference_ready[fresh]=True
        self._incoming_index=(self._incoming_index+1)%self._incoming_window
        super()._update_command()
    def reset(self,env_ids=None):
        if env_ids is None:env_ids=torch.arange(self.num_envs,device=self.device)
        self._incoming_velocity[env_ids]=0.;self._incoming_yaw[env_ids]=0.
        self._stop_reference_ready[env_ids]=False
        return super().reset(env_ids)
