#!/usr/bin/env python3
"""Read-only verification of the exact polygon_w20 train720 dataset."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "training" / "holosoma_baseline"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_manifest(paths: list[Path]) -> tuple[str, list[str]]:
    """Use actual LF bytes, two spaces, and top-level filenames, as handed off."""
    records = [f"{file_sha256(path)}  {path.name}\n" for path in sorted(paths, key=lambda p: p.name)]
    return hashlib.sha256("".join(records).encode("utf-8")).hexdigest(), records


def required_bodies(source: Path) -> set[str]:
    """Read static names without importing Holosoma, torch, or IsaacSim."""
    path = source / "src/holosoma/holosoma/config_values/wbt/g1/command.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "motion_config" for target in node.targets
        ) and isinstance(node.value, ast.Call):
            values = {keyword.arg: keyword.value for keyword in node.value.keywords}
            return set(ast.literal_eval(values["body_names_to_track"])) | set(
                ast.literal_eval(values["body_name_ref"])
            )
    raise ValueError(f"Cannot find the baseline motion body configuration in {path}")


def validate_training_data(
    data_dir: Path,
    handoff_path: Path = SOURCE / "baseline_handoff.json",
    robot_config_path: Path = ROOT / "policy/robot_config.json",
    training_source: Path | None = None,
) -> dict:
    """Reject any split/content mismatch before loading NPZ arrays; never modify data."""
    data_dir = Path(data_dir).expanduser().resolve()
    handoff_path = Path(handoff_path)
    contract = json.loads(handoff_path.read_text(encoding="utf-8"))
    expected = contract["dataset"]
    if not data_dir.is_dir():
        raise ValueError(f"Training data directory does not exist: {data_dir}")
    paths = sorted(data_dir.glob("*.npz"), key=lambda p: p.name)
    if len(paths) != expected["npz_file_count"]:
        raise ValueError(
            f"Expected original train{expected['npz_file_count']}; found {len(paths)} NPZ files in {data_dir}. "
            "Validation/test clips or a different training set are not accepted by this baseline entry point."
        )
    if not all(path.is_file() for path in paths):
        raise ValueError("An NPZ path is not a regular readable file")
    manifest_sha, _ = dataset_manifest(paths)
    if manifest_sha != expected["manifest_sha256"]:
        raise ValueError(
            "Training dataset does not match baseline_handoff.json: "
            f"expected manifest SHA256 {expected['manifest_sha256']}, found {manifest_sha}. "
            "No files were modified and training must not proceed."
        )

    # NumPy is the only non-standard dependency; no training modules are imported.
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("NumPy is required for NPZ schema verification; install the documented environment") from exc

    robot = json.loads(Path(robot_config_path).read_text(encoding="utf-8"))
    joint_names_expected = set(robot["dof_names"])
    joint_count = robot["num_dofs"]
    if len(joint_names_expected) != joint_count:
        raise ValueError("Robot configuration has duplicate or missing joint names")
    body_names_expected = required_bodies(Path(training_source or handoff_path.parent))
    numeric_fields = (
        "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w",
        "body_ang_vel_w", "reference_support_phase", "reference_support_state",
    )
    required = set(numeric_fields) | {"fps", "joint_names", "body_names"}
    frames = []
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as motion:
                missing = required - set(motion.files)
                if missing:
                    raise ValueError(f"missing keys {sorted(missing)}")
                fps = motion["fps"]
                if fps.size != 1 or not np.isfinite(fps).all() or float(fps.reshape(-1)[0]) != robot["control_hz"]:
                    raise ValueError(f"fps must equal {robot['control_hz']} Hz for this released dataset")
                joints = motion["joint_names"]
                bodies = motion["body_names"]
                if joints.ndim != 1 or joints.dtype.kind not in "US" or bodies.ndim != 1 or bodies.dtype.kind not in "US":
                    raise ValueError("joint_names/body_names must be one-dimensional string arrays")
                joint_names = [str(x) for x in joints.astype(str).tolist()]
                body_names = [str(x) for x in bodies.astype(str).tolist()]
                if len(joint_names) != joint_count or set(joint_names) != joint_names_expected:
                    raise ValueError("joint_names do not exactly cover the G1 joint set")
                if len(body_names) != len(set(body_names)) or not body_names_expected <= set(body_names):
                    raise ValueError("body_names contain duplicates or omit a required tracked body")
                joint_pos = motion["joint_pos"]
                if joint_pos.ndim != 2 or joint_pos.shape[0] < 2:
                    raise ValueError("joint_pos must contain at least two frames")
                n, b = joint_pos.shape[0], len(body_names)
                shapes = {
                    "joint_pos": (n, joint_count + 7), "joint_vel": (n, joint_count + 6),
                    "body_pos_w": (n, b, 3), "body_quat_w": (n, b, 4),
                    "body_lin_vel_w": (n, b, 3), "body_ang_vel_w": (n, b, 3),
                    "reference_support_phase": (n, 2), "reference_support_state": (n,),
                }
                for key, shape in shapes.items():
                    array = motion[key]
                    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
                        raise ValueError(f"invalid shape/type or nonfinite value in {key}; expected {shape}")
                if motion["reference_support_state"].dtype.kind not in "iu":
                    raise ValueError("reference_support_state must contain integers")
                if np.any(np.linalg.norm(joint_pos[:, 3:7], axis=1) <= 0) or np.any(
                    np.linalg.norm(motion["body_quat_w"], axis=2) <= 0
                ):
                    raise ValueError("zero-length root/body quaternion")
                frames.append(n)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            raise ValueError(f"Invalid training motion {path.name}: {exc}") from exc
    return {
        "status": "pass", "data_dir": str(data_dir), "npz_file_count": len(paths),
        "manifest_sha256": manifest_sha, "expected_manifest_sha256": expected["manifest_sha256"],
        "handoff_sha256": file_sha256(handoff_path), "fps": robot["control_hz"],
        "joint_count": joint_count, "frame_count_min": min(frames), "frame_count_max": max(frames),
        "all_numeric_fields_finite": True, "schema_checked_files": len(paths),
        "data_modified": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path, default=ROOT / "data/data_stratified_900/train")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(validate_training_data(args.data_dir), indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError) as exc:
        print(f"Training data verification failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
