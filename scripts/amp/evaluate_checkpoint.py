"""Read-only, deterministic-window evaluator for an RSL-RL checkpoint.

The evaluator loads only the policy actor, never calls the learning loop, and
writes a JSON summary plus tab-separated event and summary tables.  A fixed
velocity command is applied for the complete evaluation window so checkpoints
can be compared under the same command.
"""

from __future__ import annotations

# Launch Isaac Sim before importing simulator-dependent modules.
import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "source" / "engineai_rl_lab"))

parser = argparse.ArgumentParser(
    description="Evaluate an RSL-RL checkpoint without training or exporting it."
)
parser.add_argument("--task", type=str, default=None, help="Registered Isaac Lab task name (required).")
parser.add_argument(
    "--num_envs", type=int, default=64, help="Parallel evaluation environments (default: 64)."
)
parser.add_argument("--seed", type=int, default=42, help="Environment evaluation seed (default: 42).")
parser.add_argument(
    "--steps",
    type=int,
    default=None,
    help="Evaluation control steps. Defaults to one complete configured episode plus one step.",
)
parser.add_argument("--command_vx", type=float, default=2.35, help="Fixed forward command in m/s.")
parser.add_argument("--command_vy", type=float, default=0.0, help="Fixed lateral command in m/s.")
parser.add_argument("--command_wz", type=float, default=0.0, help="Fixed yaw-rate command in rad/s.")
parser.add_argument(
    "--evaluation_mode",
    choices=("nominal", "robust"),
    default="nominal",
    help=(
        "'nominal' disables startup domain randomization and periodic pushes; "
        "'robust' preserves the task's training-time disturbances."
    ),
)
parser.add_argument(
    "--checkpoint_path",
    type=Path,
    default=None,
    help="Exact checkpoint path. If omitted, --load_run/--checkpoint select it from the task log root.",
)
parser.add_argument(
    "--output_dir",
    type=Path,
    default=None,
    help="Report directory. Defaults to logs/evaluations/<task>/<timestamp>_<checkpoint>.",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)

cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.task is None:
    parser.error("--task is required.")
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""The remaining imports require the running Isaac Sim application."""

import csv
import json
import math
from collections import defaultdict
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.envs import multi_agent_to_single_agent
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import engineai_rl_lab.tasks  # noqa: F401


def _as_scalar(value) -> float:
    """Convert a logged scalar or tensor to a finite Python float."""
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            raise ValueError("Cannot aggregate an empty metric tensor.")
        value = value.detach().float().mean().cpu().item()
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Evaluation produced a non-finite metric: {result!r}")
    return result


def _resolve_checkpoint(agent_cfg: RslRlOnPolicyRunnerCfg) -> Path:
    if args_cli.checkpoint_path is not None:
        checkpoint = args_cli.checkpoint_path.expanduser().resolve()
    else:
        log_root = (REPO_ROOT / "logs" / "rsl_rl" / agent_cfg.experiment_name).resolve()
        checkpoint = Path(
            get_checkpoint_path(str(log_root), agent_cfg.load_run, agent_cfg.load_checkpoint)
        ).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    return checkpoint


def _configure_fixed_command(env_cfg) -> None:
    """Make every command resample return the requested fixed command."""
    try:
        command_cfg = env_cfg.commands.base_velocity
        command_cfg.ranges.lin_vel_x = (args_cli.command_vx, args_cli.command_vx)
        command_cfg.ranges.lin_vel_y = (args_cli.command_vy, args_cli.command_vy)
        command_cfg.ranges.ang_vel_z = (args_cli.command_wz, args_cli.command_wz)
        command_cfg.rel_standing_envs = 0.0
    except AttributeError as exc:
        raise ValueError(
            "This evaluator requires a 'base_velocity' command with uniform velocity ranges."
        ) from exc


def _configure_evaluation_mode(env_cfg) -> list[str]:
    """Apply the selected disturbance profile and return disabled event names."""
    if args_cli.evaluation_mode == "robust":
        return []

    disabled_events = []
    for event_name in (
        "physics_material",
        "rigid_body_mass",
        "actuator_gains",
        "add_joint_default_pos",
        "base_com",
        "push_robot",
    ):
        if getattr(env_cfg.events, event_name, None) is not None:
            setattr(env_cfg.events, event_name, None)
            disabled_events.append(event_name)
    return disabled_events


def _set_fixed_command(env: RslRlVecEnvWrapper) -> None:
    """Override the live command after reset/resampling and before observations."""
    command_term = env.unwrapped.command_manager.get_term("base_velocity")
    if not hasattr(command_term, "vel_command_b"):
        raise TypeError("The 'base_velocity' command term has no vel_command_b tensor.")
    command_term.vel_command_b[:, 0].fill_(args_cli.command_vx)
    command_term.vel_command_b[:, 1].fill_(args_cli.command_vy)
    command_term.vel_command_b[:, 2].fill_(args_cli.command_wz)
    if hasattr(command_term, "is_standing_env"):
        command_term.is_standing_env.fill_(False)
    if hasattr(command_term, "is_heading_env"):
        command_term.is_heading_env.fill_(False)


def _write_reports(output_dir: Path, summary: dict, event_rows: list[dict]) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

    with (output_dir / "summary.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["section", "name", "value"])
        for section in ("metadata", "results"):
            for name, value in summary[section].items():
                writer.writerow([section, name, value])
        for name, value in summary["metrics"].items():
            writer.writerow(["metrics", name, value])

    with (output_dir / "events.tsv").open("w", encoding="utf-8", newline="") as stream:
        fieldnames = ["step", "episodes_finished", "timeouts", "terminations", "metric", "value"]
        writer = csv.DictWriter(stream, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(event_rows)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(
    env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg,
    agent_cfg: RslRlOnPolicyRunnerCfg,
):
    """Run a fixed, actor-only evaluation window and save aggregate reports."""
    if args_cli.num_envs <= 0:
        raise ValueError("--num_envs must be positive.")
    if args_cli.steps is not None and args_cli.steps <= 0:
        raise ValueError("--steps must be positive.")

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    _configure_fixed_command(env_cfg)
    disabled_events = _configure_evaluation_mode(env_cfg)

    checkpoint = _resolve_checkpoint(agent_cfg)
    print(f"[INFO] Evaluating checkpoint read-only: {checkpoint}")

    env = None
    try:
        env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
        if isinstance(env.unwrapped, DirectMARLEnv):
            env = multi_agent_to_single_agent(env)
        env = RslRlVecEnvWrapper(env)

        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
        runner.load(
            str(checkpoint),
            load_cfg={
                "actor": True,
                "critic": False,
                "optimizer": False,
                "iteration": False,
                "rnd": False,
                "amp": False,
            },
        )
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        evaluation_steps = args_cli.steps or (int(env.max_episode_length) + 1)
        step_dt = float(env.unwrapped.step_dt)
        reward_sum = torch.zeros(env.num_envs, device=env.device)
        metric_sums: dict[str, float] = defaultdict(float)
        metric_weights: dict[str, int] = defaultdict(int)
        event_rows: list[dict] = []
        completed_episodes = 0
        timeout_episodes = 0
        terminated_episodes = 0
        executed_steps = 0

        _set_fixed_command(env)
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(1, evaluation_steps + 1):
                if not simulation_app.is_running():
                    print("[WARN] Isaac Sim stopped before the requested evaluation window completed.")
                    break
                actions = policy(obs)
                _, rewards, dones, extras = env.step(actions)
                reward_sum += rewards
                executed_steps = step

                done_count = int(dones.sum().item())
                timeouts = extras.get("time_outs")
                timeout_count = int(timeouts.sum().item()) if isinstance(timeouts, torch.Tensor) else 0
                termination_count = done_count - timeout_count
                completed_episodes += done_count
                timeout_episodes += timeout_count
                terminated_episodes += termination_count

                if done_count > 0:
                    for name, value in extras.get("log", {}).items():
                        scalar = _as_scalar(value)
                        metric_sums[name] += scalar * done_count
                        metric_weights[name] += done_count
                        event_rows.append(
                            {
                                "step": step,
                                "episodes_finished": done_count,
                                "timeouts": timeout_count,
                                "terminations": termination_count,
                                "metric": name,
                                "value": scalar,
                            }
                        )

                # The command manager may resample after a reset. Re-apply the fixed
                # command and recompute observations before the next policy call.
                _set_fixed_command(env)
                obs = env.get_observations()

        if executed_steps == 0:
            raise RuntimeError("No evaluation step was executed.")

        metrics = {
            name: metric_sums[name] / metric_weights[name]
            for name in sorted(metric_sums)
        }
        checkpoint_stat = checkpoint.stat()
        timestamp = datetime.now().astimezone()
        denominator = max(completed_episodes, 1)
        summary = {
            "metadata": {
                "created_at": timestamp.isoformat(),
                "task": args_cli.task,
                "checkpoint": str(checkpoint),
                "checkpoint_size_bytes": checkpoint_stat.st_size,
                "checkpoint_mtime": datetime.fromtimestamp(
                    checkpoint_stat.st_mtime
                ).astimezone().isoformat(),
                "experiment_name": agent_cfg.experiment_name,
                "num_envs": env.num_envs,
                "seed": agent_cfg.seed,
                "command_vx_mps": args_cli.command_vx,
                "command_vy_mps": args_cli.command_vy,
                "command_wz_radps": args_cli.command_wz,
                "evaluation_mode": args_cli.evaluation_mode,
                "disabled_events": disabled_events,
                "step_dt_seconds": step_dt,
                "configured_episode_steps": int(env.max_episode_length),
                "requested_steps": evaluation_steps,
            },
            "results": {
                "executed_steps": executed_steps,
                "simulated_seconds": executed_steps * step_dt,
                "completed_episodes": completed_episodes,
                "timeout_episodes": timeout_episodes,
                "terminated_episodes": terminated_episodes,
                "timeout_fraction": timeout_episodes / denominator,
                "early_termination_fraction": terminated_episodes / denominator,
                "mean_step_reward": reward_sum.mean().item() / executed_steps,
                "mean_window_reward_per_env": reward_sum.mean().item(),
            },
            "metrics": metrics,
        }

        if args_cli.output_dir is None:
            task_slug = args_cli.task.lower().replace("-", "_")
            run_name = f"{timestamp.strftime('%Y%m%d_%H%M%S_%f')}_{checkpoint.stem}"
            output_dir = REPO_ROOT / "logs" / "evaluations" / task_slug / run_name
        else:
            output_dir = args_cli.output_dir.expanduser().resolve()
        _write_reports(output_dir, summary, event_rows)
        print(f"[INFO] Evaluation complete: {output_dir}")
        print(json.dumps(summary["results"], indent=2, ensure_ascii=False))
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
