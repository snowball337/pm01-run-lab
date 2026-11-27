"""The newly measured multi-onset bank uses the existing coherent RSI restoration."""
import torch
from .capture_env_v28 import PM01PhaseCaptureEnv


class PM01LowerBodyCaptureEnv(PM01PhaseCaptureEnv):
    def _data(self):
        data = super()._data()
        if not getattr(self, '_multi_onset_schema_checked', False):
            if data.get('source_checkpoint_sha256') != self.cfg.capture_source_checkpoint_sha256:
                raise ValueError('Multi-onset bank source checkpoint mismatch')
            rates = data['command_stop_deceleration']
            if not torch.isclose(rates, torch.full_like(rates, .4), atol=1.e-6, rtol=0).all():
                raise ValueError('Multi-onset stopping bank must contain only0.4 rates')
            if abs(data['control_dt']-self.step_dt)>1.e-9 or abs(data['physics_dt']-self.physics_dt)>1.e-9:
                raise ValueError('Multi-onset bank simulation time step mismatch')
            holds = data['command_stop_hold']
            if (holds<5.4-1.e-5).any() or (holds>6.6+1.e-5).any():
                raise ValueError('Unexpected braking onset in multi-onset bank')
            self._multi_onset_schema_checked = True
        return data
