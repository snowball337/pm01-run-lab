"""Phase-aware stopping objective; accepted steady-running rewards are unchanged."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand import rewards as standing
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.pose import STAND_HEIGHT


def blend(env):
    t=standing.term(env)
    return (1-t.command[:,0]/1.5).clamp(0,1)


def deceleration_pose_exp(env,std=.10):
    t=standing.term(env);ids=t.stand_joint_ids
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)
    return torch.exp(-error/std**2)*blend(env)


def deceleration_pose_l2(env,scale=.10):
    t=standing.term(env);ids=t.stand_joint_ids
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)/scale**2
    return error.clamp_max(25)*blend(env)


def deceleration_height_exp(env,std=.035):
    t=standing.term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return torch.exp(-(height-STAND_HEIGHT).square()/std**2)*blend(env)


def deceleration_height_l2(env,scale=.05):
    t=standing.term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    return ((height-STAND_HEIGHT)/scale).square().clamp_max(25)*blend(env)


def stopping_pose_invalid(env,minimum_height=.74,maximum_pose_rms=.25,grace_s=1.):
    t=standing.term(env);height=t.robot.data.root_pos_w[:,2]-env.scene.env_origins[:,2]
    ids=t.stand_joint_ids
    pose=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1).sqrt()
    return t.standing_mask & (t._stand_count*env.step_dt>grace_s) & ((height<minimum_height)|(pose>maximum_pose_rms))


def gated_air_time(env,original_func,command_name,sensor_cfg,threshold):
    t=standing.term(env)
    return original_func(env,command_name=command_name,sensor_cfg=sensor_cfg,threshold=threshold)*((t.command[:,0]-.8)/.8).clamp(0,1)


def gated_regression(env,original_func,command_name,tolerance=.015,scale=.05):
    t=standing.term(env)
    return original_func(env,command_name=command_name,tolerance=tolerance,scale=scale)*(~t.stop_decelerating)
