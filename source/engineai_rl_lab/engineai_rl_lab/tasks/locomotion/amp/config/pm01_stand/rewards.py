"""Standing rewards leave the selected joint posture flexible enough for balance."""
import torch
from .pose import STAND_HEIGHT


def term(env):return env.command_manager.get_term('base_velocity')


def standing_pose_exp(env,std=.10):
    t=term(env);ids=t.stand_joint_ids
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)
    return torch.exp(-error/std**2)*t.standing_mask


def standing_quiet_exp(env,std=.30):
    t=term(env)
    error=t.robot.data.joint_vel[:,t.stand_joint_ids].square().mean(1)
    return torch.exp(-error/std**2)*t.standing_mask


def standing_height_exp(env,std=.035):
    t=term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return torch.exp(-(height-STAND_HEIGHT).square()/std**2)*t.standing_mask


def standing_contact(env):
    t=term(env)
    contact=t._contact_sensor.data.net_forces_w[:,t._foot_body_ids].norm(dim=-1)>5.
    return contact.all(1).float()*t.standing_mask


def standing_upright_l2(env):
    t=term(env)
    return t.robot.data.projected_gravity_b[:,:2].square().sum(1)*t.standing_mask


def standing_vertical_velocity_l2(env):
    t=term(env)
    return (t.robot.data.root_lin_vel_b[:,2]/.1).square()*t.standing_mask


def standing_anchor_l2(env,scale=.05):
    t=term(env)
    error=((t.robot.data.root_pos_w[:,:2]-t._stand_origin)/scale).square().sum(1).clamp_max(25.)
    return error*t.standing_mask*t._stand_origin_ready


def standing_pose_l2(env,scale=.10):
    t=term(env);ids=t.stand_joint_ids
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)/scale**2
    return error.clamp_max(25.)*t.standing_mask


def standing_height_l2(env,scale=.05):
    t=term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return ((height-STAND_HEIGHT)/scale).square().clamp_max(25.)*t.standing_mask


def standing_pose_invalid(env,minimum_height=.74,maximum_pose_rms=.25,grace_s=1.):
    t=term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    ids=t.stand_joint_ids
    pose=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1).sqrt()
    ready=env.episode_length_buf*env.step_dt>grace_s
    return t.standing_mask & ready & ((height<minimum_height)|(pose>maximum_pose_rms))
