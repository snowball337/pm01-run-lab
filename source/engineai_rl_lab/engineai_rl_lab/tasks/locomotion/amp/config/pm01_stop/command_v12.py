"""Expose the braking heading objective through the existing heading-error feature."""
import torch
from .command_v8 import PM01CaptureCommand
class PM01ObservableCaptureCommand(PM01CaptureCommand):
    @property
    def heading_error(self):
        original=super().heading_error
        if not hasattr(self,'_stop_reference_ready'):return original
        vx=self.command[:,0].clamp_min(0.)
        pose=(self.robot.data.joint_pos[:,self.stand_joint_ids]-self.stand_target[:,self.stand_joint_ids]).square().mean(1).sqrt()
        tilt=self.robot.data.projected_gravity_b[:,:2].norm(dim=1)
        gate=((2.05-vx)/.25).clamp(0,1)*torch.maximum((vx/.15).clamp(0,1),torch.maximum(((pose-.08)/.12).clamp(0,1),((tilt-.16)/.14).clamp(0,1)))
        offset=torch.atan2(torch.sin(self.stop_reference_heading-self._desired_heading),torch.cos(self.stop_reference_heading-self._desired_heading))
        shifted=original+gate*offset
        shifted=torch.atan2(shifted.sin(),shifted.cos())
        return torch.where(self.stop_profile_mask&self._stop_reference_ready,shifted,original)
