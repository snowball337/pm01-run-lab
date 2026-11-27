from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

    from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg


_FOOT_BODY_NAMES = ["LINK_ANKLE_ROLL_L", "LINK_ANKLE_ROLL_R"]
_FOREARM_ENDPOINT_BODY_NAMES = ["LINK_ELBOW_YAW_L", "LINK_ELBOW_YAW_R"]
_SHOULDER_PITCH_JOINT_NAMES = ["J13_SHOULDER_PITCH_L", "J18_SHOULDER_PITCH_R"]
_ADDITIONAL_ARM_JOINT_PAIRS = {
    "shoulder_roll": ["J14_SHOULDER_ROLL_L", "J19_SHOULDER_ROLL_R"],
    "shoulder_yaw": ["J15_SHOULDER_YAW_L", "J20_SHOULDER_YAW_R"],
    "elbow_pitch": ["J16_ELBOW_PITCH_L", "J21_ELBOW_PITCH_R"],
    "elbow_yaw": ["J17_ELBOW_YAW_L", "J22_ELBOW_YAW_R"],
}
_WAIST_YAW_JOINT_NAME = "J12_WAIST_YAW"


class PM01RunVelocityCommand(UniformVelocityCommand):
    """Forward-velocity command with evaluation-only running-gait metrics."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self._contact_sensor = env.scene.sensors["contact_forces"]
        self._foot_body_ids, _ = self._contact_sensor.find_bodies(_FOOT_BODY_NAMES, preserve_order=True)
        self._robot_foot_body_ids, _ = self.robot.find_bodies(_FOOT_BODY_NAMES, preserve_order=True)
        self._forearm_endpoint_body_ids, _ = self.robot.find_bodies(
            _FOREARM_ENDPOINT_BODY_NAMES, preserve_order=True
        )
        self._shoulder_pitch_joint_ids, _ = self.robot.find_joints(
            _SHOULDER_PITCH_JOINT_NAMES, preserve_order=True
        )
        self._additional_arm_joint_ids = {
            name: self.robot.find_joints(joint_names, preserve_order=True)[0]
            for name, joint_names in _ADDITIONAL_ARM_JOINT_PAIRS.items()
        }
        self._waist_yaw_joint_ids, _ = self.robot.find_joints([_WAIST_YAW_JOINT_NAME], preserve_order=True)

        scalar_metric_names = (
            "yaw_rate_abs_mean",
            "yaw_rate_signed_mean",
            "heading_change_signed",
            "heading_change_abs",
            "heading_travel_abs",
            "heading_tracking_error_abs_mean",
            "lateral_displacement_signed",
            "lateral_displacement_abs",
            "lateral_drift_per_meter",
            "lateral_path_length",
            "lateral_excursion_max_abs",
            "lateral_velocity_abs_mean",
            "waist_yaw_mean",
            "waist_yaw_positive_peak",
            "waist_yaw_negative_peak",
            "waist_yaw_excursion",
            "waist_yaw_peak_asymmetry",
            "left_foot_air_time_mean",
            "right_foot_air_time_mean",
            "left_foot_air_time_max",
            "right_foot_air_time_max",
            "double_flight_fraction",
            "double_flight_time_max",
            "left_swing_regression_max",
            "right_swing_regression_max",
            "left_shoulder_pitch_excursion",
            "right_shoulder_pitch_excursion",
            "shoulder_pitch_excursion_asymmetry",
            "left_forearm_endpoint_sagittal_excursion",
            "right_forearm_endpoint_sagittal_excursion",
            "forearm_endpoint_sagittal_excursion_asymmetry",
        )
        for name in scalar_metric_names:
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)
        for joint_name in _ADDITIONAL_ARM_JOINT_PAIRS:
            for metric_name in (
                f"left_{joint_name}_excursion",
                f"right_{joint_name}_excursion",
                f"{joint_name}_excursion_asymmetry",
            ):
                self.metrics[metric_name] = torch.zeros(self.num_envs, device=self.device)

        self._metric_step_count = torch.zeros(self.num_envs, device=self.device)
        self._foot_air_time_sum = torch.zeros(self.num_envs, 2, device=self.device)
        self._foot_landing_count = torch.zeros(self.num_envs, 2, device=self.device)
        self._swing_min_x = torch.zeros(self.num_envs, 2, device=self.device)
        self._swing_max_x = torch.zeros(self.num_envs, 2, device=self.device)
        self._swing_forward_started = torch.zeros(
            self.num_envs, 2, dtype=torch.bool, device=self.device
        )
        self._swing_regression = torch.zeros(self.num_envs, 2, device=self.device)
        self._shoulder_pitch_min = torch.full((self.num_envs, 2), torch.inf, device=self.device)
        self._shoulder_pitch_max = torch.full((self.num_envs, 2), -torch.inf, device=self.device)
        self._additional_arm_joint_min = {
            name: torch.full((self.num_envs, 2), torch.inf, device=self.device)
            for name in _ADDITIONAL_ARM_JOINT_PAIRS
        }
        self._additional_arm_joint_max = {
            name: torch.full((self.num_envs, 2), -torch.inf, device=self.device)
            for name in _ADDITIONAL_ARM_JOINT_PAIRS
        }
        self._forearm_endpoint_sagittal_min = torch.full(
            (self.num_envs, 2), torch.inf, device=self.device
        )
        self._forearm_endpoint_sagittal_max = torch.full(
            (self.num_envs, 2), -torch.inf, device=self.device
        )
        self._waist_yaw_sum = torch.zeros(self.num_envs, device=self.device)
        self._waist_yaw_min = torch.full((self.num_envs,), torch.inf, device=self.device)
        self._waist_yaw_max = torch.full((self.num_envs,), -torch.inf, device=self.device)
        self._heading_change = torch.zeros(self.num_envs, device=self.device)
        self._episode_start_xy = torch.zeros(self.num_envs, 2, device=self.device)
        self._episode_start_yaw = torch.zeros(self.num_envs, device=self.device)
        self._previous_root_yaw = torch.zeros(self.num_envs, device=self.device)
        self._previous_lateral_displacement = torch.zeros(self.num_envs, device=self.device)
        self._desired_heading = torch.zeros(self.num_envs, device=self.device)
        self._pose_reference_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @staticmethod
    def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
        """Extract world-frame yaw from Isaac Lab's scalar-first quaternion."""
        w, x, y, z = quat.unbind(dim=-1)
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))

    @property
    def heading_error(self) -> torch.Tensor:
        """Wrapped desired-minus-current world heading error for closed-loop control."""
        root_yaw = self._yaw_from_quat_wxyz(self.robot.data.root_quat_w)
        error = torch.atan2(torch.sin(self._desired_heading - root_yaw), torch.cos(self._desired_heading - root_yaw))
        return torch.where(self._pose_reference_valid, error, torch.zeros_like(error))

    @property
    def swing_foot_regression(self) -> torch.Tensor:
        """Per-foot backward regression after the forward swing has started, in meters."""
        return self._swing_regression

    def _update_metrics(self):
        super()._update_metrics()

        self._metric_step_count += 1.0
        self.metrics["yaw_rate_abs_mean"] += torch.abs(self.robot.data.root_ang_vel_b[:, 2])
        self.metrics["yaw_rate_signed_mean"] += self.robot.data.root_ang_vel_b[:, 2]

        root_yaw = self._yaw_from_quat_wxyz(self.robot.data.root_quat_w)
        new_reference = ~self._pose_reference_valid
        self._episode_start_xy[new_reference] = self.robot.data.root_pos_w[new_reference, :2]
        self._episode_start_yaw[new_reference] = root_yaw[new_reference]
        self._previous_root_yaw[new_reference] = root_yaw[new_reference]
        self._desired_heading[new_reference] = root_yaw[new_reference]
        self._pose_reference_valid[new_reference] = True

        continuing = ~new_reference
        self._desired_heading[continuing] += self.vel_command_b[continuing, 2] * self._env.step_dt
        self._desired_heading.copy_(
            torch.atan2(torch.sin(self._desired_heading), torch.cos(self._desired_heading))
        )
        self.metrics["heading_tracking_error_abs_mean"] += torch.abs(self.heading_error)

        yaw_delta = root_yaw - self._previous_root_yaw
        yaw_delta = torch.atan2(torch.sin(yaw_delta), torch.cos(yaw_delta))
        yaw_delta[new_reference] = 0.0
        self._heading_change += yaw_delta
        self.metrics["heading_travel_abs"] += torch.abs(yaw_delta)
        self._previous_root_yaw.copy_(root_yaw)
        self.metrics["heading_change_signed"].copy_(self._heading_change)
        self.metrics["heading_change_abs"].copy_(torch.abs(self._heading_change))

        displacement_xy = self.robot.data.root_pos_w[:, :2] - self._episode_start_xy
        start_cos = torch.cos(self._episode_start_yaw)
        start_sin = torch.sin(self._episode_start_yaw)
        forward_displacement = start_cos * displacement_xy[:, 0] + start_sin * displacement_xy[:, 1]
        lateral_displacement = -start_sin * displacement_xy[:, 0] + start_cos * displacement_xy[:, 1]
        lateral_delta = lateral_displacement - self._previous_lateral_displacement
        lateral_delta[new_reference] = 0.0
        self.metrics["lateral_displacement_signed"].copy_(lateral_displacement)
        self.metrics["lateral_displacement_abs"].copy_(torch.abs(lateral_displacement))
        self.metrics["lateral_drift_per_meter"].copy_(
            torch.abs(lateral_displacement) / torch.abs(forward_displacement).clamp_min(0.1)
        )
        self.metrics["lateral_path_length"] += torch.abs(lateral_delta)
        self.metrics["lateral_excursion_max_abs"] = torch.maximum(
            self.metrics["lateral_excursion_max_abs"], torch.abs(lateral_displacement)
        )
        lateral_velocity = (
            -start_sin * self.robot.data.root_lin_vel_w[:, 0]
            + start_cos * self.robot.data.root_lin_vel_w[:, 1]
        )
        self.metrics["lateral_velocity_abs_mean"] += torch.abs(lateral_velocity)
        self._previous_lateral_displacement.copy_(lateral_displacement)

        waist_yaw = self.robot.data.joint_pos[:, self._waist_yaw_joint_ids].squeeze(-1)
        self._waist_yaw_sum += waist_yaw
        self._waist_yaw_min = torch.minimum(self._waist_yaw_min, waist_yaw)
        self._waist_yaw_max = torch.maximum(self._waist_yaw_max, waist_yaw)
        positive_peak = torch.clamp(self._waist_yaw_max, min=0.0)
        negative_peak = torch.clamp(-self._waist_yaw_min, min=0.0)
        self.metrics["waist_yaw_positive_peak"].copy_(positive_peak)
        self.metrics["waist_yaw_negative_peak"].copy_(negative_peak)
        self.metrics["waist_yaw_excursion"].copy_(self._waist_yaw_max - self._waist_yaw_min)
        self.metrics["waist_yaw_peak_asymmetry"].copy_(torch.abs(positive_peak - negative_peak))

        current_air_time = self._contact_sensor.data.current_air_time[:, self._foot_body_ids]
        last_air_time = self._contact_sensor.data.last_air_time[:, self._foot_body_ids]
        first_contact = self._contact_sensor.compute_first_contact(self._env.step_dt)[:, self._foot_body_ids]
        first_contact_float = first_contact.to(dtype=current_air_time.dtype)
        self._foot_air_time_sum += last_air_time * first_contact_float
        self._foot_landing_count += first_contact_float

        self.metrics["left_foot_air_time_max"] = torch.maximum(
            self.metrics["left_foot_air_time_max"], current_air_time[:, 0]
        )
        self.metrics["right_foot_air_time_max"] = torch.maximum(
            self.metrics["right_foot_air_time_max"], current_air_time[:, 1]
        )

        both_airborne = torch.all(current_air_time > 0.0, dim=1)
        self.metrics["double_flight_fraction"] += both_airborne.to(dtype=current_air_time.dtype)
        simultaneous_air_time = torch.min(current_air_time, dim=1).values
        self.metrics["double_flight_time_max"] = torch.maximum(
            self.metrics["double_flight_time_max"], simultaneous_air_time
        )

        # A natural running swing may continue slightly backward immediately after
        # toe-off, but after it has advanced from its rearmost point it should not
        # reverse direction again. Track that backward regression in the horizontal
        # heading frame without constraining the desired swing duration itself.
        foot_velocity_w = self.robot.data.body_lin_vel_w[:, self._robot_foot_body_ids]
        relative_foot_velocity_w = foot_velocity_w - self.robot.data.root_lin_vel_w.unsqueeze(1)
        root_yaw_quat = yaw_quat(self.robot.data.root_quat_w).unsqueeze(1).expand(-1, 2, -1)
        relative_foot_velocity_b = quat_apply_inverse(
            root_yaw_quat.reshape(-1, 4), relative_foot_velocity_w.reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)

        foot_position_w = self.robot.data.body_pos_w[:, self._robot_foot_body_ids]
        relative_foot_position_w = foot_position_w - self.robot.data.root_pos_w.unsqueeze(1)
        relative_foot_position_b = quat_apply_inverse(
            root_yaw_quat.reshape(-1, 4), relative_foot_position_w.reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)
        foot_x = relative_foot_position_b[..., 0]
        airborne = current_air_time > 0.0

        # Reset the phase tracker whenever the foot is in contact. Before forward
        # swing starts, keep updating the rearmost position. A 2 cm advance filters
        # contact-transition jitter while detecting the real forward swing.
        in_contact = ~airborne
        self._swing_min_x[in_contact] = foot_x[in_contact]
        self._swing_max_x[in_contact] = foot_x[in_contact]
        self._swing_forward_started[in_contact] = False

        waiting = airborne & ~self._swing_forward_started
        self._swing_min_x[waiting] = torch.minimum(self._swing_min_x[waiting], foot_x[waiting])
        newly_started = waiting & (
            (foot_x - self._swing_min_x >= 0.02) & (relative_foot_velocity_b[..., 0] > 0.0)
        )
        self._swing_forward_started[newly_started] = True
        self._swing_max_x[newly_started] = foot_x[newly_started]

        progressing = airborne & self._swing_forward_started & ~newly_started
        self._swing_max_x[progressing] = torch.maximum(self._swing_max_x[progressing], foot_x[progressing])
        self._swing_regression.copy_(
            torch.where(
                airborne & self._swing_forward_started,
                torch.clamp(self._swing_max_x - foot_x, min=0.0),
                torch.zeros_like(foot_x),
            )
        )
        self.metrics["left_swing_regression_max"] = torch.maximum(
            self.metrics["left_swing_regression_max"], self._swing_regression[:, 0]
        )
        self.metrics["right_swing_regression_max"] = torch.maximum(
            self.metrics["right_swing_regression_max"], self._swing_regression[:, 1]
        )

        shoulder_pitch = self.robot.data.joint_pos[:, self._shoulder_pitch_joint_ids]
        self._shoulder_pitch_min = torch.minimum(self._shoulder_pitch_min, shoulder_pitch)
        self._shoulder_pitch_max = torch.maximum(self._shoulder_pitch_max, shoulder_pitch)
        shoulder_excursion = self._shoulder_pitch_max - self._shoulder_pitch_min
        self.metrics["left_shoulder_pitch_excursion"].copy_(shoulder_excursion[:, 0])
        self.metrics["right_shoulder_pitch_excursion"].copy_(shoulder_excursion[:, 1])
        self.metrics["shoulder_pitch_excursion_asymmetry"].copy_(
            torch.abs(shoulder_excursion[:, 0] - shoulder_excursion[:, 1])
        )

        for joint_name, joint_ids in self._additional_arm_joint_ids.items():
            joint_pos = self.robot.data.joint_pos[:, joint_ids]
            joint_min = self._additional_arm_joint_min[joint_name]
            joint_max = self._additional_arm_joint_max[joint_name]
            joint_min.copy_(torch.minimum(joint_min, joint_pos))
            joint_max.copy_(torch.maximum(joint_max, joint_pos))
            excursion = joint_max - joint_min
            self.metrics[f"left_{joint_name}_excursion"].copy_(excursion[:, 0])
            self.metrics[f"right_{joint_name}_excursion"].copy_(excursion[:, 1])
            self.metrics[f"{joint_name}_excursion_asymmetry"].copy_(
                torch.abs(excursion[:, 0] - excursion[:, 1])
            )

        forearm_position_w = self.robot.data.body_pos_w[:, self._forearm_endpoint_body_ids]
        relative_forearm_position_w = forearm_position_w - self.robot.data.root_pos_w.unsqueeze(1)
        relative_forearm_position_b = quat_apply_inverse(
            root_yaw_quat.reshape(-1, 4), relative_forearm_position_w.reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)
        forearm_x = relative_forearm_position_b[..., 0]
        self._forearm_endpoint_sagittal_min = torch.minimum(
            self._forearm_endpoint_sagittal_min, forearm_x
        )
        self._forearm_endpoint_sagittal_max = torch.maximum(
            self._forearm_endpoint_sagittal_max, forearm_x
        )
        forearm_excursion = self._forearm_endpoint_sagittal_max - self._forearm_endpoint_sagittal_min
        self.metrics["left_forearm_endpoint_sagittal_excursion"].copy_(forearm_excursion[:, 0])
        self.metrics["right_forearm_endpoint_sagittal_excursion"].copy_(forearm_excursion[:, 1])
        self.metrics["forearm_endpoint_sagittal_excursion_asymmetry"].copy_(
            torch.abs(forearm_excursion[:, 0] - forearm_excursion[:, 1])
        )

    def reset(self, env_ids: Sequence[int] | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)

        step_count = self._metric_step_count[env_ids].clamp_min(1.0)
        landing_count = self._foot_landing_count[env_ids].clamp_min(1.0)
        mean_air_time = self._foot_air_time_sum[env_ids] / landing_count

        self.metrics["yaw_rate_abs_mean"][env_ids] /= step_count
        self.metrics["yaw_rate_signed_mean"][env_ids] /= step_count
        self.metrics["heading_tracking_error_abs_mean"][env_ids] /= step_count
        self.metrics["lateral_velocity_abs_mean"][env_ids] /= step_count
        self.metrics["waist_yaw_mean"][env_ids] = self._waist_yaw_sum[env_ids] / step_count
        self.metrics["double_flight_fraction"][env_ids] /= step_count
        self.metrics["left_foot_air_time_mean"][env_ids] = mean_air_time[:, 0]
        self.metrics["right_foot_air_time_mean"][env_ids] = mean_air_time[:, 1]

        extras = super().reset(env_ids=env_ids)

        self._metric_step_count[env_ids] = 0.0
        self._foot_air_time_sum[env_ids] = 0.0
        self._foot_landing_count[env_ids] = 0.0
        self._swing_min_x[env_ids] = 0.0
        self._swing_max_x[env_ids] = 0.0
        self._swing_forward_started[env_ids] = False
        self._swing_regression[env_ids] = 0.0
        self._shoulder_pitch_min[env_ids] = torch.inf
        self._shoulder_pitch_max[env_ids] = -torch.inf
        for joint_min in self._additional_arm_joint_min.values():
            joint_min[env_ids] = torch.inf
        for joint_max in self._additional_arm_joint_max.values():
            joint_max[env_ids] = -torch.inf
        self._forearm_endpoint_sagittal_min[env_ids] = torch.inf
        self._forearm_endpoint_sagittal_max[env_ids] = -torch.inf
        self._waist_yaw_sum[env_ids] = 0.0
        self._waist_yaw_min[env_ids] = torch.inf
        self._waist_yaw_max[env_ids] = -torch.inf
        self._heading_change[env_ids] = 0.0
        self._previous_lateral_displacement[env_ids] = 0.0
        self._desired_heading[env_ids] = 0.0
        self._pose_reference_valid[env_ids] = False
        return extras


def heading_error_observation(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the closed-loop heading error maintained by the running command term."""
    command_term = env.command_manager.get_term(command_name)
    if not isinstance(command_term, PM01RunVelocityCommand):
        raise TypeError(
            f"heading_error_observation requires PM01RunVelocityCommand, got {type(command_term).__name__}."
        )
    return command_term.heading_error.unsqueeze(-1)
