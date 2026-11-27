"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import importlib.util
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


def _parse_bool(value: str) -> bool:
    """Parse an explicit true/false command-line value."""
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError(f"Expected 'true' or 'false', got: {value!r}")


# ensure repository root is on Python path for Hydra registry imports
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

# The editable install of engineai_rl_lab may resolve to a different checkout. setuptools
# appends its finder after PathFinder, so putting this workspace first makes it win.
sys.path.insert(0, str(REPO_ROOT / "source" / "engineai_rl_lab"))

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL checkpoint with RSL-RL.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of playback environments (default: 1).")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Random seed for the playback environment and runner.")
parser.add_argument(
    "--follow_camera",
    type=_parse_bool,
    default=False,
    metavar="{true,false}",
    help=(
        "Keep the viewport centered on the robot in environment 0 when true; "
        "allow free camera control when false (default: false)."
    ),
)
parser.add_argument(
    "--camera_view",
    type=str,
    choices=("diagonal", "front"),
    default="diagonal",
    help=(
        "Robot-follow camera angle. 'diagonal' uses a fixed world-aligned offset; "
        "'front' stays in front of the robot's current heading (default: diagonal)."
    ),
)
parser.add_argument(
    "--export_onnx",
    action="store_true",
    default=False,
    help="Export the selected checkpoint to ONNX before playback.",
)
parser.add_argument(
    "--export_mnn",
    action="store_true",
    default=False,
    help="Export the selected checkpoint to MNN before playback (also exports the prerequisite ONNX model).",
)

parser.add_argument(
    "--checkpoint_path", type=Path, default=None,
    help="Exact checkpoint path; bypass experiment/run lookup for isolated regression outputs.",
)

parser.add_argument("--max_steps", type=int, default=None, help="Stop after this many playback steps; default is unlimited.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.num_envs <= 0 or (args_cli.max_steps is not None and args_cli.max_steps <= 0):
    parser.error("--num_envs and --max_steps must be positive.")
if args_cli.checkpoint_path is not None and (args_cli.load_run is not None or args_cli.checkpoint is not None):
    parser.error("Choose --checkpoint_path or --load_run/--checkpoint, not both.")
# always enable cameras to record video
# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import pathlib
import subprocess
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# Import extensions to set up environment tasks
import engineai_rl_lab.tasks  # noqa: F401


def _update_front_camera(env: RslRlVecEnvWrapper) -> None:
    """Place the viewport ahead of environment 0's robot and look back at it."""
    robot = env.unwrapped.scene["robot"]
    root_pos = robot.data.root_pos_w[0]
    root_quat = robot.data.root_quat_w[0]

    # Isaac Lab quaternions use scalar-first order (w, x, y, z).
    w, x, y, z = root_quat
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))

    camera_eye = root_pos.clone()
    camera_eye[0] += 3.0 * torch.cos(yaw)
    camera_eye[1] += 3.0 * torch.sin(yaw)
    camera_eye[2] += 0.5

    env.unwrapped.sim.set_camera_view(
        eye=camera_eye.detach().cpu().tolist(),
        target=root_pos.detach().cpu().tolist(),
    )



@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Play with RSL-RL agent."""
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    # Assign after Hydra conversion: the default env seed is None, and this
    # checkout's config updater rejects a None-to-int Hydra override.
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed

    if args_cli.follow_camera and args_cli.camera_view == "diagonal":
        # Isaac Lab's viewport controller updates an asset-root-relative camera
        # after every rendered frame, so the target stays on the moving robot.
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.eye = (2.0, 2.0, 0.5)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)
        print("[INFO] Diagonal robot-follow camera enabled.")
    elif args_cli.follow_camera:
        # The native asset-root controller follows translation but not asset
        # orientation. Front view is therefore updated explicitly in the loop.
        env_cfg.viewer.origin_type = "world"
        print("[INFO] Front robot-follow camera enabled (--camera_view front).")
    else:
        print("[INFO] Free camera enabled (--follow_camera false).")

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.checkpoint_path is not None:
        checkpoint_path = args_cli.checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        resume_path = str(checkpoint_path)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)


    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    # Inference only needs the actor. This also keeps older checkpoints playable
    # when the privileged critic observation layout changes.
    ppo_runner.load(
        resume_path,
        load_cfg={"actor": True, "critic": False, "optimizer": False, "iteration": False, "rnd": False},
    )

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # Export is opt-in: ordinary playback must not overwrite artifacts or invoke
    # deployment tooling. MNN's Python wrapper tries to install telemetry
    # dependencies at import time, so call the bundled native ``_tools`` binding
    # directly instead.
    if args_cli.export_onnx or args_cli.export_mnn:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        file_basename = pathlib.Path(resume_path).stem
        onnx_filename = file_basename + ".onnx"
        ppo_runner.export_policy_to_onnx(path=export_model_dir, filename=onnx_filename)

        onnx_file = os.path.join(export_model_dir, onnx_filename)
        print(f"[INFO] Exported ONNX policy: {onnx_file}")

        if args_cli.export_mnn:
            mnn_file = os.path.join(export_model_dir, file_basename + ".mnn")
            if importlib.util.find_spec("_tools") is None:
                print("[WARN] MNN native converter (_tools) is unavailable. Skipping MNN conversion.")
            else:
                converter_code = (
                    "import sys; import _tools; "
                    "_tools.mnnconvert(['mnnconvert', *sys.argv[1:]])"
                )
                try:
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            converter_code,
                            "-f",
                            "ONNX",
                            "--modelFile",
                            onnx_file,
                            "--MNNModel",
                            mnn_file,
                            "--bizCode",
                            "MNN",
                        ],
                        check=True,
                    )
                    print(f"[INFO] Exported MNN policy: {mnn_file}")
                except subprocess.CalledProcessError as err:
                    print(f"[WARN] Failed to convert ONNX to MNN: {err}")


    # reset environment
    obs = env.get_observations()
    if args_cli.follow_camera and args_cli.camera_view == "front":
        _update_front_camera(env)
    # simulate environment
    playback_steps = 0
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
            if args_cli.follow_camera and args_cli.camera_view == "front":
                _update_front_camera(env)

        playback_steps += 1
        if args_cli.max_steps is not None and playback_steps >= args_cli.max_steps:
            break
    print(f"[INFO] Playback completed {playback_steps} steps.")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
