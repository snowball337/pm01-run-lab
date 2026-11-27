"""Continuous post-hold velocity cost and a properly scaled terminal failure cost."""
import torch
from engineai_rl_lab.tasks.locomotion.amp import mdp
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term


def stopping_forward_error_l2(env):
    t=term(env)
    active=t.stop_profile_mask&(t.stop_elapsed>=t.stop_hold)
    return (t.robot.data.root_lin_vel_b[:,0]-t.command[:,0]).square()*active


def pose_exp(env,std=.10):
    t=term(env);ids=t.stand_joint_ids
    blend=(1-t.command[:,0]/.2).clamp(0,1)
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)
    return torch.exp(-error/std**2)*blend


def pose_l2(env,scale=.20):
    t=term(env);ids=t.stand_joint_ids
    blend=(1-t.command[:,0]/.2).clamp(0,1)
    return ((t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)/scale**2).clamp_max(25)*blend


def stopping_failure(env):
    t=term(env)
    return mdp.is_terminated(env)*t.stop_profile_mask
