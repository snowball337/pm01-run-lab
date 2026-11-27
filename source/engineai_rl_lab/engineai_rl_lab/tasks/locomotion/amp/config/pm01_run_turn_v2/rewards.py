"""Geometry guard and current-state swing penalty, separate from monitoring updates."""
import torch
from isaaclab.utils.math import quat_apply_inverse
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_run_turn.rewards import straight_gate


def feet_in_body_frame(env,command_name='base_velocity'):
    term=env.command_manager.get_term(command_name);robot=term.robot
    offset=robot.data.body_pos_w[:,term._robot_foot_body_ids]-robot.data.root_pos_w[:,None,:]
    quat=robot.data.root_quat_w[:,None,:].expand(-1,2,-1)
    return quat_apply_inverse(quat.reshape(-1,4),offset.reshape(-1,3)).reshape(-1,2,3)


def feet_order_l2(env,command_name,minimum_separation=.03,scale=.05):
    position=feet_in_body_frame(env,command_name)
    gap=position[:,0,1]-position[:,1,1]
    return ((minimum_separation-gap).clamp_min(0.)/scale).square().clamp(max=16.)


def current_swing_regression_l2(env,command_name,tolerance=.015,scale=.05):
    term=env.command_manager.get_term(command_name)
    # Project in the same yaw frame as the existing tracker. Predict this step's
    # excess without mutating the tracker before CommandManager updates metrics.
    from isaaclab.utils.math import yaw_quat
    robot=term.robot
    offset=robot.data.body_pos_w[:,term._robot_foot_body_ids]-robot.data.root_pos_w[:,None,:]
    quat=yaw_quat(robot.data.root_quat_w)[:,None,:].expand(-1,2,-1)
    x=quat_apply_inverse(quat.reshape(-1,4),offset.reshape(-1,3)).reshape(-1,2,3)[...,0]
    air=term._contact_sensor.data.current_air_time[:,term._foot_body_ids]>0
    regression=torch.where(air & term._swing_forward_started,
                          (torch.maximum(term._swing_max_x,x)-x).clamp_min(0.),0.)
    return straight_gate(env,command_name)*((regression-tolerance).clamp_min(0.)/scale).square().sum(-1)
