"""Stopping follows the measured incoming line; original world reference is preserved."""
import torch
from engineai_rl_lab.tasks.locomotion.amp.config.pm01_stand.rewards import term
from .rewards_v7 import active,capture_pose_l2

def lateral_velocity_l2(env,scale=.05):
    t=term(env);v=t.robot.data.root_lin_vel_w;yaw=t.stop_reference_course
    lateral=-torch.sin(yaw)*v[:,0]+torch.cos(yaw)*v[:,1]
    return (lateral/scale).square().clamp_max(100)*active(t)*t._stop_reference_ready

def heading_l2(env,scale=.10):
    t=term(env);yaw=t._yaw_from_quat_wxyz(t.robot.data.root_quat_w)
    error=torch.atan2(torch.sin(yaw-t.stop_reference_heading),torch.cos(yaw-t.stop_reference_heading))
    return (error/scale).square().clamp_max(100)*active(t)*t._stop_reference_ready
