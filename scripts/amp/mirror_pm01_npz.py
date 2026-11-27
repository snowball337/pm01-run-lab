"""Create sagittally mirrored copies of compact PM01 AMP motion clips."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _joint_mapping(joint_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return source indices and signs for a PM01 left/right reflection."""
    anatomical_names = [name.split("_", 1)[1] for name in joint_names]
    indices: list[int] = []
    signs: list[float] = []
    for name in anatomical_names:
        if name.endswith("_L"):
            counterpart = name[:-2] + "_R"
        elif name.endswith("_R"):
            counterpart = name[:-2] + "_L"
        elif "YAW" in name:
            counterpart = name
        else:
            raise ValueError(f"No PM01 mirror rule for joint {name!r}.")
        if counterpart not in anatomical_names:
            raise ValueError(f"Missing PM01 mirror counterpart {counterpart!r} for {name!r}.")
        indices.append(anatomical_names.index(counterpart))
        signs.append(1.0 if "PITCH" in name else -1.0)
    return np.asarray(indices, dtype=np.int64), np.asarray(signs, dtype=np.float64)


def mirror_motion(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Mirror one compact GMR motion across the robot sagittal plane."""
    required = {"root_pos", "root_rot", "dof_pos", "joint_names"}
    missing = required.difference(arrays)
    if missing:
        raise KeyError(f"Missing required arrays: {sorted(missing)}")

    joint_names = [str(name) for name in arrays["joint_names"]]
    indices, signs = _joint_mapping(joint_names)
    if arrays["dof_pos"].shape[1] != len(joint_names):
        raise ValueError(
            f"dof_pos width {arrays['dof_pos'].shape[1]} does not match "
            f"joint_names length {len(joint_names)}."
        )

    mirrored = {name: np.array(value, copy=True) for name, value in arrays.items()}
    mirrored["root_pos"][:, 1] *= -1.0

    # Compact files store xyzw quaternions. For M=diag(1,-1,1), the reflected
    # orientation R'=M R M maps xyzw to (-x, y, -z, w).
    mirrored["root_rot"][:, 0] *= -1.0
    mirrored["root_rot"][:, 2] *= -1.0
    mirrored["dof_pos"] = arrays["dof_pos"][:, indices] * signs
    mirrored["mirror_source_file"] = np.asarray(str(arrays.get("mirror_source_file", "")))
    mirrored["mirror_plane"] = np.asarray("sagittal_y")
    mirrored["mirror_version"] = np.asarray(1, dtype=np.int64)
    return mirrored


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {name: np.array(data[name], copy=True) for name in data.files}


def _verify_involution(original: dict[str, np.ndarray], mirrored: dict[str, np.ndarray]) -> None:
    restored = mirror_motion(mirrored)
    for name in ("root_pos", "root_rot", "dof_pos"):
        if not np.allclose(restored[name], original[name], atol=1.0e-10, rtol=1.0e-10):
            raise RuntimeError(f"Double reflection failed to restore {name}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_folder", type=Path, required=True)
    parser.add_argument("--output_folder", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_files = sorted(args.input_folder.glob("*.npz"))
    if not input_files:
        raise FileNotFoundError(f"No NPZ files found in {args.input_folder}")
    args.output_folder.mkdir(parents=True, exist_ok=True)

    for input_path in input_files:
        output_path = args.output_folder / f"{input_path.stem}_mirrored.npz"
        if output_path.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite {output_path}; pass --overwrite explicitly.")
        original = _load_npz(input_path)
        mirrored = mirror_motion(original)
        mirrored["mirror_source_file"] = np.asarray(str(input_path.resolve()))
        _verify_involution(original, mirrored)
        np.savez_compressed(output_path, **mirrored)
        print(f"{input_path.name} -> {output_path}")


if __name__ == "__main__":
    main()
