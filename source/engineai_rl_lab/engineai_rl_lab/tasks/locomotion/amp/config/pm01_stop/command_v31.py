"""Explicit lower-body joint mapping and pure terminal posture diagnostics."""
import torch
from .command_v30 import PM01TerminalStaggerStopCommand
from .rewards_v31 import HIP_KNEE_JOINTS, ANKLE_JOINTS, terminal_lower_body_state

METRICS = (
    'stop_terminal_hip_knee_pose_rms_mean',
    'stop_terminal_hip_knee_pose_rms_max',
    'stop_terminal_ankle_pose_rms_mean',
    'stop_terminal_ankle_pose_rms_max',
    'stop_terminal_left_hip_knee_pose_rms_mean',
    'stop_terminal_right_hip_knee_pose_rms_mean',
    'stop_terminal_left_ankle_pose_rms_mean',
    'stop_terminal_right_ankle_pose_rms_mean',
    'stop_terminal_hip_knee_pose_rms_asymmetry_mean',
    'stop_terminal_ankle_pose_rms_asymmetry_mean',
)


class PM01LowerBodyStopCommand(PM01TerminalStaggerStopCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = [self.robot.joint_names[i] for i in self.stand_joint_ids]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate joint in standing target order')
        self._terminal_hip_knee_local_ids = torch.tensor([names.index(n) for n in HIP_KNEE_JOINTS], device=self.device)
        self._terminal_ankle_local_ids = torch.tensor([names.index(n) for n in ANKLE_JOINTS], device=self.device)
        self._terminal_pose_count = torch.zeros(self.num_envs, device=self.device)
        self._terminal_pose_sums = {n: torch.zeros_like(self._terminal_pose_count) for n in METRICS}
        for n in METRICS:
            self.metrics[n] = torch.zeros_like(self._terminal_pose_count)

    def _update_metrics(self):
        super()._update_metrics()
        if not hasattr(self, '_terminal_pose_count'):
            return
        _, error, phase = terminal_lower_body_state(self._env)
        active = phase > 0
        self._terminal_pose_count += active
        hip = error[:, self._terminal_hip_knee_local_ids].square()
        ankle = error[:, self._terminal_ankle_local_ids].square()
        hleft, hright = hip[:, :4].mean(1).sqrt(), hip[:, 4:].mean(1).sqrt()
        aleft, aright = ankle[:, :2].mean(1).sqrt(), ankle[:, 2:].mean(1).sqrt()
        values = {
            'stop_terminal_hip_knee_pose_rms_mean': hip.mean(1).sqrt(),
            'stop_terminal_ankle_pose_rms_mean': ankle.mean(1).sqrt(),
            'stop_terminal_left_hip_knee_pose_rms_mean': hleft,
            'stop_terminal_right_hip_knee_pose_rms_mean': hright,
            'stop_terminal_left_ankle_pose_rms_mean': aleft,
            'stop_terminal_right_ankle_pose_rms_mean': aright,
            'stop_terminal_hip_knee_pose_rms_asymmetry_mean': (hleft-hright).abs(),
            'stop_terminal_ankle_pose_rms_asymmetry_mean': (aleft-aright).abs(),
        }
        for name, value in values.items():
            self._terminal_pose_sums[name] += value * active
            self.metrics[name] = self._terminal_pose_sums[name] / self._terminal_pose_count.clamp_min(1.)
        for name, value in [('stop_terminal_hip_knee_pose_rms_max', hip.mean(1).sqrt()),
                            ('stop_terminal_ankle_pose_rms_max', ankle.mean(1).sqrt())]:
            self._terminal_pose_sums[name] = torch.maximum(self._terminal_pose_sums[name], value * active)
            self.metrics[name] = self._terminal_pose_sums[name].clone()

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        result = super().reset(env_ids)
        if hasattr(self, '_terminal_pose_count'):
            self._terminal_pose_count[env_ids] = 0.
            for n in METRICS:
                self._terminal_pose_sums[n][env_ids] = 0.
                self.metrics[n][env_ids] = 0.
        return result
