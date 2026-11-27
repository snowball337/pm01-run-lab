"""Symmetric, phase-gated terminal foot-stagger cost, in horizontal heading coordinates."""
import torch


def stagger_values(signed_stagger, command_vx, eligible, activation_speed=.6,
                   rest_tolerance=.10, stride_time=.20, scale=.05, cap=4.):
    """Return cost, phase weight, permitted distance and excess; no state mutation.

    signed_stagger > 0 means right ankle ahead. The allowance is a soft training
    dead zone, not an acceptance threshold or a support-polygon estimate.
    """
    if activation_speed <= 0 or rest_tolerance < 0 or stride_time < 0 or scale <= 0 or cap <= 0:
        raise ValueError('Invalid terminal-stagger reward parameters')
    vx=command_vx.clamp_min(0.)
    phase=((activation_speed-vx)/activation_speed).clamp(0.,1.)*eligible.to(vx.dtype)
    allowance=rest_tolerance+stride_time*vx.clamp_max(activation_speed)
    excess=(signed_stagger.abs()-allowance).clamp_min(0.)
    cost=(excess/scale).square().clamp_max(cap)*phase
    return cost,phase,allowance,excess


def terminal_stagger_state(env,command_name='base_velocity'):
    t=env.command_manager.get_term(command_name)
    feet=t.robot.data.body_link_pos_w[:,t._robot_foot_body_ids]
    # Horizontal yaw projection avoids converting swing height into fore-aft error.
    q=t.robot.data.root_quat_w
    yaw=torch.atan2(2*(q[:,0]*q[:,3]+q[:,1]*q[:,2]),1-2*(q[:,2].square()+q[:,3].square()))
    delta=feet[:,1,:2]-feet[:,0,:2]
    signed=delta[:,0]*yaw.cos()+delta[:,1]*yaw.sin()
    eligible=t.stop_profile_mask&(t.stop_elapsed>=t.stop_hold)
    cost,phase,allowance,excess=stagger_values(signed,t.command[:,0],eligible,
        activation_speed=t.cfg.terminal_stagger_activation_speed,
        rest_tolerance=t.cfg.terminal_stagger_rest_tolerance,
        stride_time=t.cfg.terminal_stagger_stride_time,
        scale=t.cfg.terminal_stagger_scale,cap=t.cfg.terminal_stagger_cap)
    return signed,cost,phase,allowance,excess


def terminal_feet_stagger_l2(env,command_name='base_velocity'):
    # Continuous across single/double support: lifting a foot cannot disable it.
    return terminal_stagger_state(env,command_name)[1]
