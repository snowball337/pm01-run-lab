"""Turn-aware overrides; no reward for making flight progressively longer."""
import math
import torch


def straight_gate(env, command_name, full=.05, off=.3):
    wz = env.command_manager.get_command(command_name)[:,2].abs()
    return ((off-wz)/(off-full)).clamp(0.,1.)


def straight_heading_error_l2(env, command_name):
    term = env.command_manager.get_term(command_name)
    return straight_gate(env, command_name)*term.heading_error.square()


def straight_swing_regression_l2(env, command_name, tolerance=.015, scale=.05):
    regression = env.command_manager.get_term(command_name).swing_foot_regression
    return straight_gate(env, command_name)*((regression-tolerance).clamp_min(0.)/scale).square().sum(-1)


def turn_aware_orientation_l2(env, command_name, max_lean_deg=18.):
    """Keep the pitch stabilizer; allow bounded roll consistent with centripetal load.

    This is an allowance, not a target lean reward. AMP and dynamics choose the pose.
    At wz=0 it reduces to the existing flat-orientation x/y squared penalty.
    """
    cmd = env.command_manager.get_command(command_name)
    gravity = env.scene['robot'].data.projected_gravity_b
    allowance = torch.atan((cmd[:,0]*cmd[:,2]).abs()/9.81).clamp(max=math.radians(max_lean_deg))
    excess = (gravity[:,1].abs()-torch.sin(allowance)).clamp_min(0.)
    return gravity[:,0].square()+excess.square()


def turn_aware_waist_deviation_l1(env, command_name, asset_cfg, turn_scale=.25):
    asset = env.scene[asset_cfg.name]
    deviation = (asset.data.joint_pos[:,asset_cfg.joint_ids]-asset.data.default_joint_pos[:,asset_cfg.joint_ids]).abs().sum(-1)
    return deviation*(turn_scale+(1-turn_scale)*straight_gate(env, command_name))
