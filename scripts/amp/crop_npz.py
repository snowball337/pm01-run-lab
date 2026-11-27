from __future__ import annotations

"""Inspect and losslessly crop compact AMP motion files.

The compact format contains ``fps``, ``root_pos``, ``root_rot`` (xyzw), and
``dof_pos``.  This tool can report kinematic statistics, suggest candidate
steady-forward intervals, and crop a half-open frame/time range without
interpolation.

Examples:

    python scripts/amp/crop_npz.py motion.npz --suggest_stable

    python scripts/amp/crop_npz.py motion.npz \
        --start_time 1.7 --end_time 3.8 \
        --output_file motion_straight_01.npz

The stability suggestions are only kinematic pre-screening.  Compact NPZ files
do not contain foot poses, contacts, collision states, or torques, so foot
sliding, ground penetration, self-collision, and knee/ankle spatial alignment
still require FK/contact analysis or visual inspection in Isaac Sim.
"""

import argparse
import math
from pathlib import Path

import numpy as np


REQUIRED_KEYS = ("fps", "root_pos", "root_rot", "dof_pos")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect and crop a compact AMP NPZ motion without interpolation."
    )
    parser.add_argument("input_file", type=Path, help="Input compact AMP .npz file.")
    parser.add_argument(
        "--output_file",
        type=Path,
        default=None,
        help="Write the selected range to this .npz file. Omit for analysis only.",
    )

    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument(
        "--start_time", type=float, default=None, help="Start time in seconds (inclusive)."
    )
    start_group.add_argument(
        "--start_frame", type=int, default=None, help="Zero-based start frame (inclusive)."
    )
    end_group = parser.add_mutually_exclusive_group()
    end_group.add_argument(
        "--end_time", type=float, default=None, help="End time in seconds (exclusive)."
    )
    end_group.add_argument(
        "--end_frame", type=int, default=None, help="Zero-based end frame (exclusive)."
    )

    parser.add_argument(
        "--suggest_stable",
        action="store_true",
        help="Suggest steady-forward candidate ranges using configurable kinematic thresholds.",
    )
    parser.add_argument(
        "--smoothing_time",
        type=float,
        default=0.4,
        help="Root-trajectory moving-average window in seconds (default: 0.4).",
    )
    parser.add_argument(
        "--min_forward_speed",
        type=float,
        default=1.0,
        help="Minimum body-forward speed in m/s (default: 1.0).",
    )
    parser.add_argument(
        "--max_forward_speed",
        type=float,
        default=3.0,
        help="Maximum body-forward speed in m/s (default: 3.0).",
    )
    parser.add_argument(
        "--max_lateral_speed",
        type=float,
        default=0.6,
        help="Maximum absolute body-lateral speed in m/s (default: 0.6).",
    )
    parser.add_argument(
        "--max_path_turn_rate",
        type=float,
        default=0.6,
        help="Maximum absolute trajectory-heading rate in rad/s (default: 0.6).",
    )
    parser.add_argument(
        "--max_horizontal_accel",
        type=float,
        default=5.0,
        help="Maximum smoothed horizontal root acceleration in m/s^2 (default: 5.0).",
    )
    parser.add_argument(
        "--max_joint_speed",
        type=float,
        default=None,
        help="Optional maximum absolute joint speed in rad/s for every frame.",
    )
    parser.add_argument(
        "--min_duration",
        type=float,
        default=1.0,
        help="Minimum suggested interval duration in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--merge_gap",
        type=float,
        default=0.15,
        help="Merge failing gaps no longer than this many seconds (default: 0.15).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Allow overwriting an existing output file."
    )
    return parser


def _load_motion(path: Path) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Motion file does not exist: {path}")
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Input must be an .npz file: {path}")

    with np.load(path, allow_pickle=False) as archive:
        missing = set(REQUIRED_KEYS).difference(archive.files)
        if missing:
            raise KeyError(f"Missing required arrays: {sorted(missing)}")
        data = {name: archive[name].copy() for name in archive.files}

    fps = float(data["fps"])
    root_pos = np.asarray(data["root_pos"])
    root_rot = np.asarray(data["root_rot"])
    dof_pos = np.asarray(data["dof_pos"])

    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be finite and positive, got {fps}")
    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"root_pos must have shape [T, 3], got {root_pos.shape}")
    if root_rot.ndim != 2 or root_rot.shape[1] != 4:
        raise ValueError(f"root_rot must have shape [T, 4] in xyzw order, got {root_rot.shape}")
    if dof_pos.ndim != 2:
        raise ValueError(f"dof_pos must have shape [T, D], got {dof_pos.shape}")

    num_frames = dof_pos.shape[0]
    if num_frames < 2:
        raise ValueError("Motion must contain at least two frames.")
    if root_pos.shape[0] != num_frames or root_rot.shape[0] != num_frames:
        raise ValueError(
            "Frame count mismatch: "
            f"root_pos={root_pos.shape[0]}, root_rot={root_rot.shape[0]}, dof_pos={num_frames}"
        )
    for name in ("root_pos", "root_rot", "dof_pos"):
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Non-finite values found in {name}")
    if np.any(np.linalg.norm(root_rot, axis=1) < 1.0e-6):
        raise ValueError("root_rot contains a zero-length quaternion.")
    return data


def _resolve_range(args: argparse.Namespace, fps: float, num_frames: int) -> tuple[int, int]:
    if args.start_time is not None:
        if not math.isfinite(args.start_time) or args.start_time < 0.0:
            raise ValueError(f"--start_time must be finite and non-negative, got {args.start_time}")
        start_frame = round(args.start_time * fps)
    else:
        start_frame = args.start_frame if args.start_frame is not None else 0

    if args.end_time is not None:
        if not math.isfinite(args.end_time) or args.end_time < 0.0:
            raise ValueError(f"--end_time must be finite and non-negative, got {args.end_time}")
        end_frame = round(args.end_time * fps)
    else:
        end_frame = args.end_frame if args.end_frame is not None else num_frames

    if start_frame < 0:
        raise ValueError(f"Start frame must be non-negative, got {start_frame}")
    if end_frame > num_frames:
        raise ValueError(f"End frame {end_frame} exceeds motion length {num_frames}")
    if end_frame - start_frame < 2:
        raise ValueError(
            f"Selected range must contain at least two frames, got [{start_frame}, {end_frame})"
        )
    return start_frame, end_frame


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float64, copy=True)
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.full(window, 1.0 / window, dtype=np.float64)
    return np.stack(
        [np.convolve(padded[:, column], kernel, mode="valid") for column in range(values.shape[1])],
        axis=1,
    )


def _rotate_inverse_xyzw(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Rotate vectors by the inverse of normalized xyzw quaternions."""
    quaternion = quaternion.astype(np.float64, copy=False)
    quaternion = quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)
    inverse_xyz = -quaternion[:, :3]
    w = quaternion[:, 3:4]
    first_cross = np.cross(inverse_xyz, vector)
    return vector + 2.0 * (w * first_cross + np.cross(inverse_xyz, first_cross))


def _compute_metrics(data: dict[str, np.ndarray], smoothing_time: float) -> dict[str, np.ndarray]:
    fps = float(data["fps"])
    if not math.isfinite(smoothing_time) or smoothing_time < 0.0:
        raise ValueError(f"--smoothing_time must be finite and non-negative, got {smoothing_time}")
    window = max(1, round(smoothing_time * fps))
    smoothed_root_pos = _moving_average(np.asarray(data["root_pos"], dtype=np.float64), window)
    world_velocity = np.gradient(smoothed_root_pos, 1.0 / fps, axis=0)
    body_velocity = _rotate_inverse_xyzw(
        np.asarray(data["root_rot"], dtype=np.float64), world_velocity
    )
    horizontal_accel = np.linalg.norm(
        np.gradient(world_velocity[:, :2], 1.0 / fps, axis=0), axis=1
    )

    path_heading = np.unwrap(np.arctan2(world_velocity[:, 1], world_velocity[:, 0]))
    path_turn_rate = np.gradient(path_heading, 1.0 / fps)
    joint_velocity = np.gradient(
        np.asarray(data["dof_pos"], dtype=np.float64), 1.0 / fps, axis=0
    )
    joint_accel = np.gradient(joint_velocity, 1.0 / fps, axis=0)
    return {
        "body_velocity": body_velocity,
        "world_velocity": world_velocity,
        "horizontal_accel": horizontal_accel,
        "path_turn_rate": path_turn_rate,
        "joint_velocity": joint_velocity,
        "joint_accel": joint_accel,
    }


def _quantile(values: np.ndarray, probability: float) -> float:
    return float(np.quantile(values, probability))


def _print_report(
    data: dict[str, np.ndarray],
    metrics: dict[str, np.ndarray],
    start_frame: int,
    end_frame: int,
    title: str,
) -> None:
    fps = float(data["fps"])
    selection = slice(start_frame, end_frame)
    body_velocity = metrics["body_velocity"][selection]
    path_turn_rate = metrics["path_turn_rate"][selection]
    horizontal_accel = metrics["horizontal_accel"][selection]
    joint_velocity = metrics["joint_velocity"][selection]
    joint_accel = metrics["joint_accel"][selection]
    root_pos = np.asarray(data["root_pos"])[selection]
    root_rot = np.asarray(data["root_rot"])[selection]
    dof_pos = np.asarray(data["dof_pos"])[selection]

    max_joint_step = float(np.max(np.abs(np.diff(dof_pos, axis=0))))
    quat_norm_error = float(np.max(np.abs(np.linalg.norm(root_rot, axis=1) - 1.0)))
    print(f"\n{title}")
    print(
        f"  frames: [{start_frame}, {end_frame}) / {data['dof_pos'].shape[0]}  "
        f"time: [{start_frame / fps:.3f}, {end_frame / fps:.3f}) s  "
        f"duration: {(end_frame - start_frame) / fps:.3f} s"
    )
    print(f"  fps: {fps:g}  dofs: {data['dof_pos'].shape[1]}")
    print(
        "  body forward vx p05/median/p95: "
        f"{_quantile(body_velocity[:, 0], 0.05):.3f} / "
        f"{_quantile(body_velocity[:, 0], 0.50):.3f} / "
        f"{_quantile(body_velocity[:, 0], 0.95):.3f} m/s"
    )
    print(f"  |body lateral vy| p95: {_quantile(np.abs(body_velocity[:, 1]), 0.95):.3f} m/s")
    print(f"  |path turn rate| p95: {_quantile(np.abs(path_turn_rate), 0.95):.3f} rad/s")
    print(f"  horizontal root accel p95: {_quantile(horizontal_accel, 0.95):.3f} m/s^2")
    print(f"  |joint velocity| p99: {_quantile(np.abs(joint_velocity), 0.99):.3f} rad/s")
    print(f"  |joint acceleration| p99: {_quantile(np.abs(joint_accel), 0.99):.3f} rad/s^2")
    print(f"  max per-frame joint step: {max_joint_step:.6f} rad")
    print(f"  root z range: {np.ptp(root_pos[:, 2]):.4f} m")
    print(f"  max quaternion norm error: {quat_norm_error:.3e}")


def _true_runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    boundaries = np.flatnonzero(np.diff(mask.astype(np.int8)) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [mask.size]))
    return [(int(start), int(end), bool(mask[start])) for start, end in zip(starts, ends)]


def _suggest_ranges(
    args: argparse.Namespace,
    data: dict[str, np.ndarray],
    metrics: dict[str, np.ndarray],
    search_start: int,
    search_end: int,
) -> list[tuple[int, int]]:
    fps = float(data["fps"])
    for name in (
        "min_forward_speed",
        "max_forward_speed",
        "max_lateral_speed",
        "max_path_turn_rate",
        "max_horizontal_accel",
        "min_duration",
        "merge_gap",
    ):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"--{name} must be finite and non-negative, got {value}")
    if args.min_forward_speed > args.max_forward_speed:
        raise ValueError("--min_forward_speed cannot exceed --max_forward_speed")
    if args.max_joint_speed is not None and (
        not math.isfinite(args.max_joint_speed) or args.max_joint_speed <= 0.0
    ):
        raise ValueError("--max_joint_speed must be finite and positive")

    body_velocity = metrics["body_velocity"]
    stable = (
        (body_velocity[:, 0] >= args.min_forward_speed)
        & (body_velocity[:, 0] <= args.max_forward_speed)
        & (np.abs(body_velocity[:, 1]) <= args.max_lateral_speed)
        & (np.abs(metrics["path_turn_rate"]) <= args.max_path_turn_rate)
        & (metrics["horizontal_accel"] <= args.max_horizontal_accel)
    )
    if args.max_joint_speed is not None:
        stable &= np.max(np.abs(metrics["joint_velocity"]), axis=1) <= args.max_joint_speed

    search_mask = np.zeros_like(stable)
    search_mask[search_start:search_end] = True
    stable &= search_mask

    max_gap_frames = round(args.merge_gap * fps)
    if max_gap_frames > 0:
        for start, end, is_true in _true_runs(stable):
            if (
                not is_true
                and start > search_start
                and end < search_end
                and end - start <= max_gap_frames
                and stable[start - 1]
                and stable[end]
            ):
                stable[start:end] = True

    min_frames = max(2, math.ceil(args.min_duration * fps))
    ranges = [
        (start, end)
        for start, end, is_true in _true_runs(stable)
        if is_true and end - start >= min_frames
    ]

    print("\nCandidate steady-forward ranges (kinematic pre-screen only)")
    print(
        "  thresholds: "
        f"vx=[{args.min_forward_speed:g}, {args.max_forward_speed:g}] m/s, "
        f"|vy|<={args.max_lateral_speed:g} m/s, "
        f"|path turn|<={args.max_path_turn_rate:g} rad/s, "
        f"horizontal accel<={args.max_horizontal_accel:g} m/s^2"
    )
    if not ranges:
        print("  none")
    for index, (start, end) in enumerate(ranges, start=1):
        body = body_velocity[start:end]
        print(
            f"  {index:2d}. frames [{start}, {end})  "
            f"time [{start / fps:.3f}, {end / fps:.3f}) s  "
            f"duration={(end - start) / fps:.3f} s  "
            f"median_vx={np.median(body[:, 0]):.3f} m/s"
        )
    print(
        "  NOTE: These ranges do not prove correct foot contact, absence of foot sliding, "
        "or correct knee/ankle spatial alignment."
    )
    return ranges


def _write_crop(
    input_path: Path,
    output_path: Path,
    data: dict[str, np.ndarray],
    start_frame: int,
    end_frame: int,
    force: bool,
) -> None:
    if output_path.suffix.lower() != ".npz":
        raise ValueError(f"--output_file must end in .npz: {output_path}")
    if output_path.resolve() == input_path.resolve():
        raise ValueError("Input and output paths must differ; in-place cropping is not allowed.")
    if output_path.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    output = {name: value.copy() for name, value in data.items()}
    for name in ("root_pos", "root_rot", "dof_pos"):
        output[name] = output[name][start_frame:end_frame].copy()
    fps = float(data["fps"])
    output["crop_parent_file"] = np.asarray(str(input_path.resolve()))
    output["crop_start_frame"] = np.asarray(start_frame, dtype=np.int64)
    output["crop_end_frame_exclusive"] = np.asarray(end_frame, dtype=np.int64)
    output["crop_start_time"] = np.asarray(start_frame / fps, dtype=np.float64)
    output["crop_end_time_exclusive"] = np.asarray(end_frame / fps, dtype=np.float64)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output)
    print(f"\nWrote cropped motion: {output_path}")


def main() -> None:
    args = _build_parser().parse_args()
    data = _load_motion(args.input_file)
    fps = float(data["fps"])
    num_frames = data["dof_pos"].shape[0]
    start_frame, end_frame = _resolve_range(args, fps, num_frames)
    metrics = _compute_metrics(data, args.smoothing_time)

    _print_report(data, metrics, 0, num_frames, "Full motion")
    if start_frame != 0 or end_frame != num_frames:
        _print_report(data, metrics, start_frame, end_frame, "Selected range")
    if args.suggest_stable:
        _suggest_ranges(args, data, metrics, start_frame, end_frame)
    if args.output_file is not None:
        _write_crop(
            args.input_file,
            args.output_file,
            data,
            start_frame,
            end_frame,
            args.force,
        )


if __name__ == "__main__":
    main()
