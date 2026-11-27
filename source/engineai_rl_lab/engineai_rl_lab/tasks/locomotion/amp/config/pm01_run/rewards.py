from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def yaw_rate_error_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared yaw-rate tracking error without exponential saturation."""
    command = env.command_manager.get_command(command_name)
    asset = env.scene[asset_cfg.name]
    return torch.square(command[:, 2] - asset.data.root_ang_vel_b[:, 2])


def heading_error_l2(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Penalize wrapped world-heading error maintained by the running command term."""
    command_term = env.command_manager.get_term(command_name)
    heading_error = getattr(command_term, "heading_error", None)
    if heading_error is None:
        raise TypeError(f"Command term {command_name!r} does not expose a heading_error property.")
    return torch.square(heading_error)


def swing_foot_regression_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    tolerance: float = 0.015,
    scale: float = 0.05,
) -> torch.Tensor:
    """Penalize a swing foot moving backward again after forward swing has begun.

    ``tolerance`` allows the small kinematic jitter present in the retargeted expert
    clips. ``scale`` keeps the normalized penalty numerically useful without using
    an artificially large reward weight.
    """
    if tolerance < 0.0:
        raise ValueError("tolerance must be non-negative.")
    if scale <= 0.0:
        raise ValueError("scale must be positive.")

    command_term = env.command_manager.get_term(command_name)
    regression = getattr(command_term, "swing_foot_regression", None)
    if regression is None:
        raise TypeError(f"Command term {command_name!r} does not expose swing_foot_regression.")
    normalized_excess = torch.clamp(regression - tolerance, min=0.0) / scale
    return torch.sum(torch.square(normalized_excess), dim=1)
