from __future__ import annotations

"""Replay compact AMP motions (GMR Skeleton1 NPZ) in Isaac Lab.

Playback is real-time by default (one motion second per wall-clock second).
Use --no-real-time to play as fast as rendering allows.

python scripts/amp/replay_npz.py --robot pm01 --input_file datasets/amp/pm01/data/walk_left_fast_001_Skeleton1.npz
python scripts/amp/replay_npz.py --robot t800 --input_file <path_to_motion.npz>

python scripts/amp/replay_npz.py --robot pm01 --input_folder datasets/amp/pm01/data

# Per-file ranges from a tab-separated playlist:
python scripts/amp/replay_npz.py --robot pm01 --playlist_file motion_ranges.tsv \
    --enter_to_advance true
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import csv
import select
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import AppLauncher

DEFAULT_INPUT_FILE = "datasets/amp/pm01/data/walk_left_fast_001_Skeleton1.npz"


def _parse_bool(value: str) -> bool:
    """Parse an explicit true/false command-line value."""
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError(f"Expected 'true' or 'false', got: {value!r}")


# add argparse arguments
parser = argparse.ArgumentParser(description="Replay converted motions.")
parser.add_argument("--registry_name", type=str, default=None, help="The name of the wandb registry.")
parser.add_argument(
    "--input_file",
    type=str,
    default=None,
    help="Path to a single local .npz motion file.",
)
parser.add_argument(
    "--input_folder",
    type=str,
    default=None,
    help="Path to a folder containing .npz motion files to play in sequence.",
)
parser.add_argument(
    "--playlist_file",
    type=str,
    default=None,
    help=(
        "Path to a tab-separated playlist with file, start_time, end_time, and optional label "
        "columns. Relative motion paths are resolved from the playlist directory."
    ),
)
parser.add_argument(
    "--robot", type=str, default="pm01", choices=["pm01", "t800"], help="Robot type to use."
)
parser.add_argument(
    "--real_time",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Play at the motion file's recorded real-world speed (default: True). Use --no-real-time to play as fast as rendering allows.",
)
parser.add_argument(
    "--follow_camera",
    type=_parse_bool,
    default=True,
    metavar="{true,false}",
    help="Force the camera to follow the robot when true; allow free camera control when false (default: true).",
)
parser.add_argument(
    "--status_interval",
    type=float,
    default=0.0,
    help=(
        "Print the current frame and kinematic status at this interval in motion seconds. "
        "Use 0 to disable (default: 0)."
    ),
)
parser.add_argument(
    "--show_clip_label",
    type=_parse_bool,
    default=True,
    metavar="{true,false}",
    help=(
        "Show a persistent Isaac Sim window with the current clip index and file name "
        "(default: true)."
    ),
)
parser.add_argument(
    "--enter_to_advance",
    type=_parse_bool,
    default=False,
    metavar="{true,false}",
    help=(
        "Loop the selected range of the current clip until Enter is pressed, then advance "
        "to the next file. Ctrl+C exits cleanly (default: false)."
    ),
)
start_group = parser.add_mutually_exclusive_group()
start_group.add_argument(
    "--start_time",
    type=float,
    default=None,
    help="Start playback at this time in seconds (inclusive).",
)
start_group.add_argument(
    "--start_frame",
    type=int,
    default=None,
    help="Start playback at this zero-based frame index (inclusive).",
)
end_group = parser.add_mutually_exclusive_group()
end_group.add_argument(
    "--end_time",
    type=float,
    default=None,
    help="Stop playback at this time in seconds (exclusive).",
)
end_group.add_argument(
    "--end_frame",
    type=int,
    default=None,
    help="Stop playback at this zero-based frame index (exclusive).",
)

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.math import quat_apply_inverse

##
# Pre-defined configs
##
from engineai_rl_lab.tasks.locomotion.amp.robots.pm01 import PM01_CFG, PM_WAIST_DFS_JOINT_NAMES
from engineai_rl_lab.tasks.locomotion.amp.robots.t800 import T800_CFG
from engineai_rl_lab.tasks.locomotion.amp.utils.AMP_data_loader import (
    _angular_velocity_world,
    _forward_difference,
    _validate_compact_motion,
)


def _without_head_joints(joint_names: list[str]) -> list[str]:
    """Return the AMP motion joints, excluding head joints from replayed joint arrays."""
    return [name for name in joint_names if "HEAD" not in name]


# Joint-name synonyms across robot variants (e.g. PM01 "WAIST_YAW" vs T800 "TORSO_YAW").
# Motions exported with one variant's joint labels can then be replayed on the other.
_JOINT_NAME_SYNONYMS = [("WAIST_YAW", "TORSO_YAW")]


def _match_joint_names_to_robot(joint_names: list[str], robot: Articulation) -> list[str]:
    """Map motion joint names onto the robot's actual joint names, resolving known synonyms."""
    available = set(robot.joint_names)
    resolved: list[str] = []
    for name in joint_names:
        if name in available:
            resolved.append(name)
            continue
        matched = None
        for left, right in _JOINT_NAME_SYNONYMS:
            for candidate in (name.replace(left, right), name.replace(right, left)):
                if candidate != name and candidate in available:
                    matched = candidate
                    break
            if matched is not None:
                break
        resolved.append(matched if matched is not None else name)
    return resolved


ROBOT_CFGS = {
    "pm01": PM01_CFG,
    "t800": T800_CFG,
}

ROBOT_JOINT_NAMES = {
    "pm01": _without_head_joints(PM_WAIST_DFS_JOINT_NAMES),
    "t800": _without_head_joints(T800_CFG.joint_sdk_names),
}


@dataclass
class CompactMotion:
    """One compact Skeleton1 clip in Isaac Lab conventions."""

    fps: float
    time_step_total: int
    root_pos_w: torch.Tensor
    root_quat_w: torch.Tensor
    root_lin_vel_w: torch.Tensor
    root_ang_vel_w: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor


@dataclass(frozen=True)
class MotionSpec:
    """One motion file and its optional clip-specific playback range."""

    path: str
    start_time: float | None = None
    end_time: float | None = None
    label: str | None = None


def _find_motion_files_in_folder(input_path: str) -> list[str]:
    """Return all .npz files in a folder, sorted by name."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Motion folder does not exist: {path}")
    if not path.is_dir():
        raise ValueError(f"--input_folder must be a directory, got: {path}")
    motion_files = sorted(path.glob("*.npz"))
    if not motion_files:
        raise FileNotFoundError(f"No .npz motion files found in folder: {path}")
    return [str(file) for file in motion_files]


def _load_compact_motion(motion_file: str, device: str) -> CompactMotion:
    """Load a GMR Skeleton1 NPZ: fps, root_pos, root_rot (xyzw), dof_pos."""
    with np.load(motion_file, allow_pickle=True) as data:
        required_keys = {"fps", "root_pos", "root_rot", "dof_pos"}
        missing_keys = required_keys.difference(data.files)
        if missing_keys:
            raise KeyError(
                f"Motion '{motion_file}' is not compact Skeleton1 format. "
                f"Missing required arrays: {sorted(missing_keys)}"
            )
        fps = float(data["fps"])
        root_pos = np.asarray(data["root_pos"])
        root_rot = np.asarray(data["root_rot"])
        dof_pos = np.asarray(data["dof_pos"])
        _validate_compact_motion(motion_file, fps, root_pos, root_rot, dof_pos)

    dt = 1.0 / fps
    root_pos_w = torch.as_tensor(root_pos, dtype=torch.float32, device=device)
    # Compact GMR files store quaternions as xyzw; Isaac Lab uses wxyz.
    root_quat_w = torch.as_tensor(root_rot[:, [3, 0, 1, 2]], dtype=torch.float32, device=device)
    root_quat_w = root_quat_w / torch.linalg.vector_norm(root_quat_w, dim=1, keepdim=True).clamp_min(1.0e-8)
    joint_pos = torch.as_tensor(dof_pos, dtype=torch.float32, device=device)
    return CompactMotion(
        fps=fps,
        time_step_total=joint_pos.shape[0],
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        root_lin_vel_w=_forward_difference(root_pos_w, dt),
        root_ang_vel_w=_angular_velocity_world(root_quat_w, dt),
        joint_pos=joint_pos,
        joint_vel=_forward_difference(joint_pos, dt),
    )


@configclass
class ReplayMotionsSceneCfg(InteractiveSceneCfg):
    """Configuration for a replay motions scene."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

    robot: ArticulationCfg = ROBOT_CFGS[args_cli.robot].replace(prim_path="{ENV_REGEX_NS}/Robot")


def _load_motion(
    motion_file: str, robot: Articulation, sim: sim_utils.SimulationContext
) -> tuple[CompactMotion, float, list[int] | slice, int]:
    motion = _load_compact_motion(motion_file, sim.device)
    sim_dt = 1.0 / motion.fps
    print(f"[INFO]: Motion fps={motion.fps:.3f}, duration={motion.time_step_total / motion.fps:.2f}s")
    num_motion_joints = motion.joint_pos.shape[-1]
    num_sim_joints = robot.data.default_joint_pos.shape[-1]
    fallback_joint_names = ROBOT_JOINT_NAMES[args_cli.robot]
    resolved_joint_names = _match_joint_names_to_robot(fallback_joint_names, robot)

    if num_motion_joints >= len(resolved_joint_names):
        robot_joint_indexes = robot.find_joints(resolved_joint_names, preserve_order=True)[0]
        num_robot_joints = len(resolved_joint_names)
        print(
            f"[INFO]: Compact motion has {num_motion_joints} DOF columns "
            f"(J00..J22 plus optional head). Replaying {num_robot_joints} joints "
            "in configured AMP motion joint order."
        )
    elif num_motion_joints == num_sim_joints:
        robot_joint_indexes = slice(None)
        num_robot_joints = num_sim_joints
        print(
            f"[INFO]: Motion has {num_motion_joints} joint columns, matching the AMP robot joint order."
        )
    else:
        robot_joint_indexes = slice(None)
        num_robot_joints = num_sim_joints

    if num_motion_joints < num_robot_joints:
        raise RuntimeError(
            f"Motion has {num_motion_joints} joint columns, but robot '{args_cli.robot}' expects "
            f"{num_robot_joints} replay joints."
        )
    if num_motion_joints > num_robot_joints:
        print(
            f"[WARN]: Motion has {num_motion_joints} joint columns, but robot '{args_cli.robot}' matched "
            f"{num_robot_joints} joints. Extra joint columns (typically head) will be ignored."
        )

    return motion, sim_dt, robot_joint_indexes, num_robot_joints


def _resolve_playback_range(motion: CompactMotion, motion_spec: MotionSpec) -> tuple[int, int]:
    """Resolve the requested half-open playback range for one motion."""
    if motion_spec.start_time is not None:
        if not np.isfinite(motion_spec.start_time) or motion_spec.start_time < 0.0:
            raise ValueError(
                f"start_time must be finite and non-negative, got {motion_spec.start_time}"
            )
        start_frame = round(motion_spec.start_time * motion.fps)
    elif args_cli.start_time is not None:
        if not np.isfinite(args_cli.start_time) or args_cli.start_time < 0.0:
            raise ValueError(f"--start_time must be finite and non-negative, got {args_cli.start_time}")
        start_frame = round(args_cli.start_time * motion.fps)
    else:
        start_frame = args_cli.start_frame if args_cli.start_frame is not None else 0

    if motion_spec.end_time is not None:
        if not np.isfinite(motion_spec.end_time) or motion_spec.end_time < 0.0:
            raise ValueError(
                f"end_time must be finite and non-negative, got {motion_spec.end_time}"
            )
        end_frame = round(motion_spec.end_time * motion.fps)
    elif args_cli.end_time is not None:
        if not np.isfinite(args_cli.end_time) or args_cli.end_time < 0.0:
            raise ValueError(f"--end_time must be finite and non-negative, got {args_cli.end_time}")
        end_frame = round(args_cli.end_time * motion.fps)
    else:
        end_frame = args_cli.end_frame if args_cli.end_frame is not None else motion.time_step_total

    if start_frame < 0:
        raise ValueError(f"Start frame must be non-negative, got {start_frame}")
    if end_frame > motion.time_step_total:
        raise ValueError(
            f"End frame {end_frame} exceeds motion length {motion.time_step_total} "
            f"({motion.time_step_total / motion.fps:.3f}s)."
        )
    if start_frame >= end_frame:
        raise ValueError(
            f"Playback range must contain at least one frame, got [{start_frame}, {end_frame})."
        )

    print(
        f"[INFO]: Playback range [{start_frame}, {end_frame}) "
        f"= [{start_frame / motion.fps:.3f}s, {end_frame / motion.fps:.3f}s), "
        f"duration={(end_frame - start_frame) / motion.fps:.3f}s"
    )
    return start_frame, end_frame


def _parse_playlist_time(value: str | None, column: str, row_number: int) -> float | None:
    """Parse one optional time value from a playlist row."""
    if value is None or not value.strip():
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(
            f"Playlist row {row_number} has invalid {column}={value!r}; expected seconds."
        ) from exc
    if not np.isfinite(parsed) or parsed < 0.0:
        raise ValueError(
            f"Playlist row {row_number} requires finite non-negative {column}, got {value!r}."
        )
    return parsed


def _load_playlist(playlist_file: str) -> list[MotionSpec]:
    """Load clip-specific motion ranges from a tab-separated playlist."""
    playlist_path = Path(playlist_file)
    if not playlist_path.is_file():
        raise FileNotFoundError(f"Playlist file does not exist: {playlist_path}")

    with playlist_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required_columns = {"file", "start_time", "end_time"}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Playlist must contain tab-separated columns {sorted(required_columns)}; "
                f"missing {sorted(missing_columns)}."
            )

        motion_specs: list[MotionSpec] = []
        for row_number, row in enumerate(reader, start=2):
            raw_file = (row.get("file") or "").strip()
            if not raw_file:
                raise ValueError(f"Playlist row {row_number} has an empty file column.")
            motion_path = Path(raw_file)
            if not motion_path.is_absolute():
                motion_path = playlist_path.parent / motion_path
            if not motion_path.is_file():
                raise FileNotFoundError(
                    f"Playlist row {row_number} motion file does not exist: {motion_path}"
                )
            if motion_path.suffix.lower() != ".npz":
                raise ValueError(
                    f"Playlist row {row_number} file must be an .npz motion: {motion_path}"
                )

            start_time = _parse_playlist_time(row.get("start_time"), "start_time", row_number)
            end_time = _parse_playlist_time(row.get("end_time"), "end_time", row_number)
            if start_time is not None and end_time is not None and start_time >= end_time:
                raise ValueError(
                    f"Playlist row {row_number} requires start_time < end_time, got "
                    f"[{start_time}, {end_time})."
                )
            label = (row.get("label") or "").strip() or None
            motion_specs.append(
                MotionSpec(
                    path=str(motion_path.absolute()),
                    start_time=start_time,
                    end_time=end_time,
                    label=label,
                )
            )

    if not motion_specs:
        raise ValueError(f"Playlist contains no motion rows: {playlist_path}")
    return motion_specs


def _resolve_motion_specs() -> list[MotionSpec]:
    input_sources = [
        args_cli.registry_name,
        args_cli.input_file,
        args_cli.input_folder,
        args_cli.playlist_file,
    ]
    if sum(source is not None for source in input_sources) > 1:
        raise ValueError(
            "Specify only one of --registry_name, --input_file, --input_folder, or --playlist_file."
        )

    if args_cli.playlist_file is not None:
        global_range_values = (
            args_cli.start_time,
            args_cli.start_frame,
            args_cli.end_time,
            args_cli.end_frame,
        )
        if any(value is not None for value in global_range_values):
            raise ValueError(
                "Do not combine --playlist_file with global --start_time/--start_frame/"
                "--end_time/--end_frame; put each range in the playlist."
            )
        return _load_playlist(args_cli.playlist_file)

    if args_cli.registry_name is not None:
        registry_name = args_cli.registry_name
        if ":" not in registry_name:
            registry_name += ":latest"

        import wandb

        api = wandb.Api()
        artifact = api.artifact(registry_name)
        return [MotionSpec(path=str(Path(artifact.download()) / "motion.npz"))]

    if args_cli.input_folder is not None:
        return [
            MotionSpec(path=motion_file)
            for motion_file in _find_motion_files_in_folder(args_cli.input_folder)
        ]

    input_file = args_cli.input_file or DEFAULT_INPUT_FILE
    path = Path(input_file)
    if not path.exists():
        raise FileNotFoundError(f"Motion file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"--input_file must be a .npz file, got: {path}")
    return [MotionSpec(path=str(path))]


_DEFAULT_CAMERA_OFFSET = np.array([2.0, 2.0, 0.5], dtype=float)


def _get_viewport_camera_eye() -> np.ndarray | None:
    """Read the current viewport camera eye so user orbit/zoom is preserved."""
    try:
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        eye = ViewportCameraState().position_world
    except Exception:
        return None
    return np.array([float(eye[0]), float(eye[1]), float(eye[2])], dtype=float)


def _follow_robot_camera(
    sim: sim_utils.SimulationContext, robot_pos: np.ndarray, last_robot_pos: np.ndarray | None
) -> np.ndarray:
    """Keep the camera locked on the robot while preserving the current view direction."""
    robot_pos = np.asarray(robot_pos, dtype=float)
    if last_robot_pos is None:
        sim.set_camera_view(robot_pos + _DEFAULT_CAMERA_OFFSET, robot_pos)
        return robot_pos

    delta = robot_pos - last_robot_pos
    if float(np.linalg.norm(delta)) < 1.0e-8:
        return last_robot_pos

    eye = _get_viewport_camera_eye()
    if eye is None:
        eye = last_robot_pos + _DEFAULT_CAMERA_OFFSET
    sim.set_camera_view(eye + delta, robot_pos)
    return robot_pos


def _create_clip_status_window():
    """Create a small persistent UI window identifying the current motion clip."""
    if not args_cli.show_clip_label or getattr(args_cli, "headless", False):
        return None, None

    try:
        import omni.ui as ui

        window = ui.Window(
            "AMP Replay - Current Clip",
            width=620,
            height=140,
            visible=True,
            dock_preference=ui.DockPreference.LEFT_TOP,
        )
        with window.frame:
            with ui.VStack(spacing=4, height=0):
                ui.Label("Current AMP clip", height=24, style={"font_size": 18})
                label = ui.Label("", height=96, word_wrap=True, style={"font_size": 22})
        return window, label
    except Exception as exc:
        print(f"[WARN]: Could not create the clip status window: {exc}", flush=True)
        return None, None


def _announce_motion(
    motion_index: int,
    motion_specs: list[MotionSpec],
    motion: CompactMotion,
    start_frame: int,
    end_frame: int,
    clip_label,
) -> None:
    """Identify the current clip in both the terminal and Isaac Sim UI."""
    clip_number = motion_index + 1
    clip_total = len(motion_specs)
    motion_spec = motion_specs[motion_index]
    file_name = Path(motion_spec.path).name
    display_name = f"{motion_spec.label}: {file_name}" if motion_spec.label else file_name
    range_duration = (end_frame - start_frame) / motion.fps
    title = f"CLIP {clip_number}/{clip_total}"

    print("\n" + "=" * 88, flush=True)
    print(f"[{title}] {display_name}", flush=True)
    print(
        f"[{title}] frames=[{start_frame}, {end_frame}), duration={range_duration:.3f}s",
        flush=True,
    )
    print("=" * 88, flush=True)

    if clip_label is not None:
        prompt = "\nPress ENTER for next clip; Ctrl+C to exit" if args_cli.enter_to_advance else ""
        clip_label.text = f"{title}\n{display_name}{prompt}"


def _consume_enter_press() -> bool:
    """Return true once for each complete line available on standard input."""
    if not args_cli.enter_to_advance:
        return False
    try:
        readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    except (OSError, ValueError):
        return False
    if not readable:
        return False
    return sys.stdin.readline() != ""


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    # Extract scene entities
    robot: Articulation = scene["robot"]
    motion_specs = _resolve_motion_specs()
    motion_index = 0
    motion, sim_dt, robot_joint_indexes, num_robot_joints = _load_motion(
        motion_specs[motion_index].path, robot, sim
    )
    start_frame, end_frame = _resolve_playback_range(motion, motion_specs[motion_index])
    clip_status_window, clip_status_label = _create_clip_status_window()
    if not np.isfinite(args_cli.status_interval) or args_cli.status_interval < 0.0:
        raise ValueError(
            f"--status_interval must be finite and non-negative, got {args_cli.status_interval}"
        )
    status_frame_interval = (
        max(1, round(args_cli.status_interval * motion.fps))
        if args_cli.status_interval > 0.0
        else None
    )
    _announce_motion(
        motion_index,
        motion_specs,
        motion,
        start_frame,
        end_frame,
        clip_status_label,
    )
    if args_cli.real_time:
        print("[INFO]: Real-time playback enabled (use --no-real-time to disable).")
    if args_cli.enter_to_advance:
        print(
            "[INFO]: Interactive playback enabled: the selected range loops; "
            "press Enter for the next clip, or Ctrl+C to exit.",
            flush=True,
        )
    time_steps = torch.full((scene.num_envs,), start_frame - 1, dtype=torch.long, device=sim.device)
    next_frame_time = time.perf_counter()
    last_robot_pos: np.ndarray | None = None
    if args_cli.follow_camera:
        print("[INFO]: Forced camera follow enabled (--follow_camera true).")
    else:
        initial_robot_pos = (motion.root_pos_w[start_frame] + scene.env_origins[0]).cpu().numpy()
        sim.set_camera_view(initial_robot_pos + _DEFAULT_CAMERA_OFFSET, initial_robot_pos)
        print("[INFO]: Free camera enabled (--follow_camera false).")

    # Simulation loop
    while simulation_app.is_running():
        time_steps += 1
        reached_range_end = bool(torch.any(time_steps >= end_frame))
        advance_requested = _consume_enter_press()
        if reached_range_end and args_cli.enter_to_advance and not advance_requested:
            time_steps[:] = start_frame
            next_frame_time = time.perf_counter()
        elif reached_range_end or advance_requested:
            motion_index = (motion_index + 1) % len(motion_specs)
            motion, sim_dt, robot_joint_indexes, num_robot_joints = _load_motion(
                motion_specs[motion_index].path, robot, sim
            )
            start_frame, end_frame = _resolve_playback_range(motion, motion_specs[motion_index])
            status_frame_interval = (
                max(1, round(args_cli.status_interval * motion.fps))
                if args_cli.status_interval > 0.0
                else None
            )
            _announce_motion(
                motion_index,
                motion_specs,
                motion,
                start_frame,
                end_frame,
                clip_status_label,
            )
            time_steps[:] = start_frame
            next_frame_time = time.perf_counter()

        root_states = robot.data.default_root_state.clone()
        root_states[:, :3] = motion.root_pos_w[time_steps] + scene.env_origins
        root_states[:, 3:7] = motion.root_quat_w[time_steps]
        root_states[:, 7:10] = motion.root_lin_vel_w[time_steps]
        root_states[:, 10:] = motion.root_ang_vel_w[time_steps]

        joint_pos = robot.data.default_joint_pos.clone()
        joint_vel = robot.data.default_joint_vel.clone()
        joint_pos[:, robot_joint_indexes] = motion.joint_pos[time_steps][:, :num_robot_joints]
        joint_vel[:, robot_joint_indexes] = motion.joint_vel[time_steps][:, :num_robot_joints]

        if status_frame_interval is not None:
            frame = int(time_steps[0].item())
            if (frame - start_frame) % status_frame_interval == 0:
                root_lin_vel_b = quat_apply_inverse(
                    motion.root_quat_w[frame : frame + 1],
                    motion.root_lin_vel_w[frame : frame + 1],
                )[0]
                root_ang_vel_b = quat_apply_inverse(
                    motion.root_quat_w[frame : frame + 1],
                    motion.root_ang_vel_w[frame : frame + 1],
                )[0]
                max_joint_speed = motion.joint_vel[frame, :num_robot_joints].abs().max()
                file_name = Path(motion_specs[motion_index].path).name
                print(
                    f"[STATUS clip={motion_index + 1}/{len(motion_specs)} file={file_name}] "
                    f"frame={frame}/{motion.time_step_total} "
                    f"source_time={frame / motion.fps:.3f}s "
                    f"range_time={(frame - start_frame) / motion.fps:.3f}s "
                    f"base_v=({root_lin_vel_b[0].item():.3f}, "
                    f"{root_lin_vel_b[1].item():.3f}, {root_lin_vel_b[2].item():.3f})m/s "
                    f"base_w=({root_ang_vel_b[0].item():.3f}, "
                    f"{root_ang_vel_b[1].item():.3f}, {root_ang_vel_b[2].item():.3f})rad/s "
                    f"max_joint_speed={max_joint_speed.item():.3f}rad/s"
                )

        robot.write_root_state_to_sim(root_states)
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        if args_cli.follow_camera:
            last_robot_pos = _follow_robot_camera(sim, root_states[0, :3].cpu().numpy(), last_robot_pos)
        scene.write_data_to_sim()
        sim.render()  # We don't want physic (sim.step())
        scene.update(sim_dt)

        if args_cli.real_time:
            next_frame_time += sim_dt
            remaining = next_frame_time - time.perf_counter()
            if remaining > 0.0:
                time.sleep(remaining)
            else:
                next_frame_time = time.perf_counter()


def main():
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim_cfg.dt = 0.02
    sim = SimulationContext(sim_cfg)

    scene_cfg = ReplayMotionsSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO]: Ctrl+C received; closing replay.", flush=True)
    finally:
        simulation_app.close()
