"""The captured heading persists into standing; it never fades with pose recovery."""
import torch
from .command_v8 import PM01CaptureCommand
class PM01PersistentCaptureCommand(PM01CaptureCommand):
    @property
    def heading_error(self):
        original=super().heading_error
        if not hasattr(self,'_stop_reference_ready'):return original
        blend=((2.05-self.command[:,0].clamp_min(0.))/.25).clamp(0,1)
        offset=self.stop_reference_heading-self._desired_heading
        offset=torch.atan2(offset.sin(),offset.cos())
        shifted=original+blend*offset
        shifted=torch.atan2(shifted.sin(),shifted.cos())
        return torch.where(self.stop_profile_mask&self._stop_reference_ready,shifted,original)
