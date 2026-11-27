"""Balanced, rate-limited body-velocity commands and regime-specific diagnostics."""
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommandCfg
from isaaclab.utils import configclass

from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run.command import PM01RunVelocityCommand


class PM01RunTurnVelocityCommand(PM01RunVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target_command = torch.zeros_like(self.vel_command_b)
        # Describes the completed physical interval, even if the next command changes.
        self.amp_condition = torch.zeros_like(self.vel_command_b)
        self._phase_count = torch.zeros(self.num_envs, 3, device=self.device)
        self._phase_vx_error = torch.zeros_like(self._phase_count)
        self._phase_yaw_error = torch.zeros_like(self._phase_count)
        self._cross_track_sum = torch.zeros(self.num_envs, device=self.device)
        self._curvature_error_sum = torch.zeros_like(self._cross_track_sum)
        self._straight_origin = torch.zeros(self.num_envs, 2, device=self.device)
        self._straight_yaw = torch.zeros(self.num_envs, device=self.device)
        self._straight_reference_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._was_straight = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for phase in ('straight', 'left', 'right'):
            for suffix in ('vx_error_abs_mean', 'yaw_error_abs_mean', 'exposure_s'):
                self.metrics[f'{phase}_{suffix}'] = torch.zeros(self.num_envs, device=self.device)
        for name in ('straight_cross_track_abs_mean', 'straight_cross_track_max_abs',
                     'turn_curvature_error_abs_mean'):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def curriculum_yaw_limit(self):
        progress = min(float(self._env.common_step_counter) / max(1, self.cfg.yaw_curriculum_steps), 1.)
        return self.cfg.initial_yaw_limit + progress*(self.cfg.final_yaw_limit-self.cfg.initial_yaw_limit)

    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        super()._resample_command(env_ids)
        sampled = self.vel_command_b[env_ids].clone()
        # The superclass overwrites the live command: restore it for a smooth ramp.
        previous = getattr(self, '_command_before_resample', None)
        if previous is not None:
            self.vel_command_b[env_ids] = previous[env_ids]
        first = self.command_counter[env_ids] == 0
        lo, hi = self.cfg.ranges.ang_vel_z
        if lo != hi:
            if not lo < 0 < hi:
                raise ValueError('Run/turn sampling needs yaw bounds spanning zero, or a fixed evaluation command.')
            cap = min(-lo, hi, self.curriculum_yaw_limit)
            r = torch.rand(len(env_ids), device=self.device)
            magnitude = self.cfg.minimum_turn_rate + torch.rand_like(r)*(cap-self.cfg.minimum_turn_rate)
            sampled[:, 2] = torch.where(r < self.cfg.straight_fraction, 0.,
                torch.where(r < (1+self.cfg.straight_fraction)/2, magnitude, -magnitude))
        self.target_command[env_ids] = sampled
        # Phase 1 does not teach stand/start: begin with forward running commands,
        # then slew yaw from zero on reset. Equal yaw bounds are evaluator overrides.
        self.vel_command_b[env_ids[first]] = sampled[first]
        if lo != hi:
            self.vel_command_b[env_ids[first], 2] = 0.

    def _resample(self, env_ids):
        self._command_before_resample = self.vel_command_b.clone()
        super()._resample(env_ids)
        self._command_before_resample = None

    def _update_command(self):
        limit = self.vel_command_b.new_tensor([self.cfg.max_forward_acceleration,
            self.cfg.max_forward_acceleration, self.cfg.max_yaw_acceleration])*self._env.step_dt
        self.vel_command_b.add_(torch.clamp(self.target_command-self.vel_command_b, -limit, limit))
        self.is_standing_env[:] = False
        # Fixed-bound evaluation deliberately bypasses the curriculum/ramp.
        if self.cfg.ranges.ang_vel_z[0] == self.cfg.ranges.ang_vel_z[1]:
            self.vel_command_b.copy_(self.target_command)
        now_straight = self.vel_command_b[:, 2].abs() <= self.cfg.straight_threshold
        entering = now_straight & ~self._was_straight
        yaw = self._yaw_from_quat_wxyz(self.robot.data.root_quat_w)
        # When a turn ends, hold the achieved heading rather than correcting the
        # accumulated turn error with an unwanted further turn at wz=0.
        self._desired_heading[entering] = yaw[entering]
        self._straight_reference_valid[~now_straight] = False
        self._was_straight.copy_(now_straight)

    def _update_metrics(self):
        self.amp_condition.copy_(self.vel_command_b)
        super()._update_metrics()
        cmd = self.vel_command_b
        phase = torch.stack((cmd[:,2].abs() <= self.cfg.straight_threshold,
                             cmd[:,2] > self.cfg.straight_threshold,
                             cmd[:,2] < -self.cfg.straight_threshold), dim=1)
        self._phase_count += phase
        self._phase_vx_error += phase*(self.robot.data.root_lin_vel_b[:,0]-cmd[:,0]).abs().unsqueeze(1)
        self._phase_yaw_error += phase*(self.robot.data.root_ang_vel_b[:,2]-cmd[:,2]).abs().unsqueeze(1)
        straight = phase[:,0]
        new = straight & ~self._straight_reference_valid
        self._straight_origin[new] = self.robot.data.root_pos_w[new,:2]
        self._straight_yaw[new] = self._yaw_from_quat_wxyz(self.robot.data.root_quat_w)[new]
        self._straight_reference_valid.copy_(straight)
        delta = self.robot.data.root_pos_w[:,:2]-self._straight_origin
        cross = (-torch.sin(self._straight_yaw)*delta[:,0]+torch.cos(self._straight_yaw)*delta[:,1]).abs()
        self._cross_track_sum += cross*straight
        self.metrics['straight_cross_track_max_abs'] = torch.maximum(
            self.metrics['straight_cross_track_max_abs'], cross*straight)
        actual_curvature = self.robot.data.root_ang_vel_b[:,2]/self.robot.data.root_lin_vel_b[:,0].abs().clamp_min(.5)
        target_curvature = cmd[:,2]/cmd[:,0].clamp_min(.5)
        self._curvature_error_sum += (actual_curvature-target_curvature).abs()*(~straight)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        for i, phase in enumerate(('straight', 'left', 'right')):
            count = self._phase_count[env_ids,i].clamp_min(1.)
            self.metrics[f'{phase}_vx_error_abs_mean'][env_ids] = self._phase_vx_error[env_ids,i]/count
            self.metrics[f'{phase}_yaw_error_abs_mean'][env_ids] = self._phase_yaw_error[env_ids,i]/count
            self.metrics[f'{phase}_exposure_s'][env_ids] = self._phase_count[env_ids,i]*self._env.step_dt
        self.metrics['straight_cross_track_abs_mean'][env_ids] = self._cross_track_sum[env_ids]/self._phase_count[env_ids,0].clamp_min(1.)
        self.metrics['turn_curvature_error_abs_mean'][env_ids] = self._curvature_error_sum[env_ids]/self._phase_count[env_ids,1:].sum(-1).clamp_min(1.)
        extras = super().reset(env_ids)
        for value in (self._phase_count, self._phase_vx_error, self._phase_yaw_error,
                      self._cross_track_sum, self._curvature_error_sum, self.amp_condition):
            value[env_ids] = 0.
        self._straight_reference_valid[env_ids] = False
        self._was_straight[env_ids] = True
        return extras


@configclass
class PM01RunTurnVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type = PM01RunTurnVelocityCommand
    straight_fraction: float = .5
    straight_threshold: float = .05
    minimum_turn_rate: float = .15
    # Default is a fixed gentle-turn stage, expanded only after evaluation. Setting
    # different initial/final limits explicitly enables a step-based curriculum.
    initial_yaw_limit: float = .35
    final_yaw_limit: float = .35
    yaw_curriculum_steps: int = 1500*24
    max_forward_acceleration: float = 1.
    max_yaw_acceleration: float = .6


def completed_interval_command(env, command_name):
    return env.command_manager.get_term(command_name).amp_condition
