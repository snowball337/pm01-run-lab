"""Additional terminal lower-body posture costs; explicit symmetric joint groups."""
import torch

HIP_KNEE_JOINTS = (
    'J00_HIP_PITCH_L', 'J01_HIP_ROLL_L', 'J02_HIP_YAW_L', 'J03_KNEE_PITCH_L',
    'J06_HIP_PITCH_R', 'J07_HIP_ROLL_R', 'J08_HIP_YAW_R', 'J09_KNEE_PITCH_R',
)
ANKLE_JOINTS = (
    'J04_ANKLE_PITCH_L', 'J05_ANKLE_ROLL_L',
    'J10_ANKLE_PITCH_R', 'J11_ANKLE_ROLL_R',
)


def terminal_pose_phase(command_vx, stop_profile_mask, stop_elapsed, stop_hold, activation_speed=.2):
    if activation_speed <= 0:
        raise ValueError('Terminal pose activation speed must be positive')
    eligible = stop_profile_mask & (stop_elapsed >= stop_hold)
    return ((activation_speed-command_vx.clamp_min(0.))/activation_speed).clamp(0., 1.) * eligible


def grouped_pose_cost(error, joint_indices, phase, scale=.2, cap=25.):
    if scale <= 0 or cap <= 0 or len(joint_indices) == 0:
        raise ValueError('Invalid terminal pose group or scaling')
    mse = error[:, joint_indices].square().mean(1)
    return (mse / scale**2).clamp_max(cap) * phase


def terminal_lower_body_state(env, command_name='base_velocity'):
    t = env.command_manager.get_term(command_name)
    error = t.robot.data.joint_pos[:, t.stand_joint_ids] - t.stand_target[:, t.stand_joint_ids]
    phase = terminal_pose_phase(t.command[:, 0], t.stop_profile_mask, t.stop_elapsed, t.stop_hold,
                               t.cfg.terminal_pose_activation_speed)
    return t, error, phase


def terminal_hip_knee_pose_l2(env, command_name='base_velocity', scale=.2, cap=25.):
    t, error, phase = terminal_lower_body_state(env, command_name)
    return grouped_pose_cost(error, t._terminal_hip_knee_local_ids, phase, scale, cap)


def terminal_ankle_pose_l2(env, command_name='base_velocity', scale=.2, cap=25.):
    t, error, phase = terminal_lower_body_state(env, command_name)
    return grouped_pose_cost(error, t._terminal_ankle_local_ids, phase, scale, cap)
