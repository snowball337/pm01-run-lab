"""Explicitly scaled capture objectives, confined to the stopping profile."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term

def active(t):return t.stop_profile_mask&(t.stop_elapsed>=t.stop_hold)

def lateral_velocity_l2(env,scale=.05):
    t=term(env);v=t.robot.data.root_lin_vel_w
    lateral=-torch.sin(t._desired_heading)*v[:,0]+torch.cos(t._desired_heading)*v[:,1]
    return (lateral/scale).square().clamp_max(100)*active(t)

def heading_l2(env,scale=.10):
    t=term(env)
    return (t.heading_error/scale).square().clamp_max(100)*active(t)

def capture_pose_l2(env,scale=.08):
    t=term(env);ids=t.stand_joint_ids
    error=(t.robot.data.joint_pos[:,ids]-t.stand_target[:,ids]).square().mean(1)
    return (error/scale**2).clamp_max(100)*(1-t.command[:,0]/.2).clamp(0,1)*active(t)
