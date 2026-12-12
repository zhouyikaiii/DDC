#!/usr/bin/env python3
"""Evaluate a released baseline using the fixed benchmark-v1 clean protocol."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from protocol_io import atomic_json, load_split_manifest, sha256_file, validate_raw


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def code_digest(root=ROOT):
    shared = ("wbt_rollout.py", "metrics.py", "contact_protocol.py", "protocol_io.py", "metric_schema.json")
    files = sorted([*root.joinpath("benchmark/baselines").glob("*.py"),
                    *(root / "eval" / name for name in shared), root / "tools/run_baseline.py",
                    root / "configs/baselines.json"])
    return digest_json({p.relative_to(root).as_posix(): sha256_file(p) for p in files})


def verify_models(method, model_root):
    checked = {}
    for item in method["weights"]:
        path = model_root / item["path"]
        if not path.is_file() or path.stat().st_size != item["size_bytes"]:
            raise ValueError(f"Missing or wrong-size model: {path}; see docs/baselines.md")
        actual = sha256_file(path)
        if actual != item["sha256"]:
            raise ValueError(f"Model SHA256 mismatch: {path}")
        checked[item["name"]] = {"path": str(path), "sha256": actual}
    return checked


def verify_upstream(method, path):
    if "upstream" not in method:
        return None
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
                            capture_output=True, check=True)
    commit = result.stdout.strip()
    if commit != method["upstream"]["commit"]:
        raise ValueError(f"Upstream commit mismatch: {path}; expected {method['upstream']['commit']}")
    for extra in ([], ["--cached"]):
        if subprocess.run(["git", "-C", str(path), "diff", *extra, "--quiet", "--", "."]).returncode:
            raise ValueError(f"Tracked upstream files are modified: {path}")
    return commit


def adapter_environment(method_name, models, upstream, root=ROOT):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("WBT_", "PROTO_", "HGPT_", "OMNI_")) or key in (
            "DDC_BASELINE_REQUEST", "DDC_BASELINE_WORK", "PYTHONPATH", "PYTHONHOME", "PYTHON_EXEC"
        ):
            env.pop(key, None)
    env.update({"PYTHONHASHSEED": "0", "CUDA_VISIBLE_DEVICES": "", "MUJOCO_GL": "egl",
                "PYTHONDONTWRITEBYTECODE": "1", "WBT_ORT_THREADS": "1", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                "WBT_EVAL_ROBOT_XML": str(root / "robot/g1_29dof/g1_29dof.xml"),
                "DDC_ROBOT_META_ONNX": str(root / "benchmark/baselines/robot_meta.onnx"),
                "PYTHONPATH": os.pathsep.join([str(root / "eval"), str(root / "benchmark/baselines")]),
                "PROTO_NOISE": "0", "PROTO_DELAY": "0", "OMNI_CLEAN": "1", "OMNI_SEED": "0",
                "HGPT_POLICY_TYPE": "transformer", "HGPT_HISTORY_LEN": "16"})
    names = {"protomotions": "PROTO_ONNX", "mosaic": "MOSAIC_ONNX", "twist": "TWIST_WEIGHTS",
             "gmt": "GMT_WEIGHTS", "humanoid_gpt": "HGPT_ONNX", "holomotion": "HOLO_ONNX"}
    if method_name in names:
        env[names[method_name]] = models["policy"]["path"]
    if method_name == "sonic":
        env["SONIC_DIR"] = str(Path(models["encoder"]["path"]).parent)
    if method_name == "omnixtreme":
        env["OMNI_MODEL_DIR"] = str(Path(models["base_policy"]["path"]).parent)
    upstream_names = {"twist": "TWIST_REPO", "gmt": "GMT_REPO", "omnixtreme": "OMNI_REPO",
                      "humanoid_gpt": "HUMANOID_GPT_REPO", "holomotion": "HOLO_REPO"}
    if method_name in upstream_names:
        env[upstream_names[method_name]] = str(upstream)
    return env


def runtime_info(python, env):
    script = """import sys,json,platform,importlib.metadata as m
names=['numpy','scipy','mujoco','torch','onnx','onnxruntime','onnxruntime-gpu','warp-lang','jax','jaxlib','omegaconf']
versions={}
for name in names:
 try: versions[name]=m.version(name)
 except m.PackageNotFoundError: pass
print(json.dumps({'python':platform.python_version(),'platform':platform.platform(),'packages':versions}))
"""
    result = subprocess.run([str(python), "-c", script], env=env, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def select_motions(manifest, data_dir, split, requested):
    rows = load_split_manifest(manifest, split)
    by_id = {row["motion_id"]: row for row in rows}
    if requested and (len(set(requested)) != len(requested) or not set(requested) <= set(by_id)):
        raise ValueError("Requested motion IDs must be unique members of the fixed split")
    checksums = {}
    for line in (manifest.parent / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.strip()] = digest
    selected = []
    for mid in sorted(requested or by_id):
        path = data_dir / f"sample_{mid}_mj.npz"
        actual = sha256_file(path)
        expected = checksums.get(f"{split}/{path.name}")
        if expected is None or actual != expected:
            raise ValueError(f"Motion content does not match the released split: {path}")
        selected.append({**by_id[mid], "path": path, "data_sha256": actual})
    return selected


def run(args):
    config = json.loads((ROOT / "configs/baselines.json").read_text())
    method = config["methods"][args.method]
    for relative, expected in config["shared_assets"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Shared plant/metadata SHA256 mismatch: {relative}")
    python = Path(shutil.which(args.python) or args.python).expanduser().resolve()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("--python must identify the native environment's executable")
    upstream = (args.upstream or args.upstream_root / args.method).expanduser().resolve()
    models = verify_models(method, args.model_root.expanduser().resolve())
    commit = verify_upstream(method, upstream)
    env = adapter_environment(args.method, models, upstream)
    runtime = runtime_info(python, env)
    manifest = args.manifest.resolve()
    for name, path in (("manifest_sha256", manifest),
                       ("checksums_sha256", manifest.parent / "SHA256SUMS")):
        if sha256_file(path) != config["dataset"][name]:
            raise ValueError(f"Authoritative split metadata SHA256 mismatch: {path}")
    rows = select_motions(manifest, args.data.expanduser().resolve(), args.split, args.motion)
    output = args.out.expanduser().resolve() / args.method / "benchmark-v1" / args.split / "clean"
    raw_dir = output / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    model_hashes = {k: v["sha256"] for k, v in models.items()}
    checkpoint_hash = next(iter(model_hashes.values())) if len(model_hashes) == 1 else digest_json(model_hashes)
    base_identity = {"method": args.method, "protocol": "benchmark-v1", "condition": "clean",
                     "split": args.split, "evaluation_seed": 0, "checkpoint_sha256": checkpoint_hash,
                     "model_sha256": model_hashes, "code_sha256": code_digest(),
                     "metric_sha256": sha256_file(ROOT / "eval/metrics.py"),
                     "contact_protocol_sha256": sha256_file(ROOT / "eval/contact_protocol.py"),
                     "manifest_sha256": sha256_file(manifest), "upstream_commit": commit,
                     "runtime_sha256": digest_json(runtime),
                     "robot_sha256": sha256_file(ROOT / "robot/g1_29dof/g1_29dof.xml")}
    identities = {r["motion_id"]: {**base_identity, "motion_id": r["motion_id"], "class": r["class"],
                                     "data_sha256": r["data_sha256"]} for r in rows}
    pending = []
    for row in rows:
        path = raw_dir / f"{row['motion_id']}__seed0.json"
        if path.exists():
            validate_raw(json.loads(path.read_text()), identities[row["motion_id"]])
        else:
            pending.append(row)
    if not pending:
        print(json.dumps({"status": "complete", "method": args.method, "reused": len(rows), "raw_dir": str(raw_dir)}))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="adapter-", dir=output) as work_name:
        work = Path(work_name)
        staged = work / "motions"
        staged.mkdir()
        for row in pending:
            (staged / row["path"].name).symlink_to(row["path"])
        request = {"identities": identities, "runtime": runtime, "raw_dir": str(raw_dir)}
        atomic_json(work / "request.json", request)
        env.update(DDC_BASELINE_REQUEST=str(work / "request.json"), DDC_BASELINE_WORK=str(work))
        legacy = work / "adapter_output"
        mode = [] if args.method == "protomotions" else ["runm" if args.method == "holomotion" else "fullruns"]
        command = [str(python), str(ROOT / "benchmark/baselines" / method["adapter"]), *mode,
                   str(staged), args.method, "0", "1"]
        if args.method == "protomotions":
            command.append("1")
        command.append(str(legacy))
        launch_keys = ("CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "MUJOCO_GL", "WBT_ORT_THREADS",
                       "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                       "PROTO_NOISE", "PROTO_DELAY", "OMNI_CLEAN", "OMNI_SEED", "HGPT_POLICY_TYPE",
                       "HGPT_HISTORY_LEN", "WBT_EVAL_ROBOT_XML", "DDC_ROBOT_META_ONNX", "PYTHONPATH")
        atomic_json(output / "run.json", {
            "identities": identities, "runtime": runtime,
            "entrypoint_command": [sys.executable, *sys.argv], "adapter_command": command,
            "launch_environment": {key: env[key] for key in launch_keys},
            "models": models, "upstream": str(upstream) if commit else None,
            "motion_inputs": {r["motion_id"]: str(r["path"]) for r in rows},
            "pending": [r["motion_id"] for r in pending],
            "selection_scope": "complete_split" if len(rows) == 90 else "partial",
        })
        with (output / "adapter.log").open("a") as log:
            status = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        for p in legacy.glob("*.json"):
            shutil.copy2(p, output / ("adapter_" + p.name))
        if status:
            raise ValueError(f"Adapter exited {status}; inspect {output / 'adapter.log'}")
    for mid, identity in identities.items():
        path = raw_dir / f"{mid}__seed0.json"
        if not path.is_file():
            raise ValueError(f"Adapter did not produce complete metrics for {mid}; inspect {output / 'adapter.log'}")
        validate_raw(json.loads(path.read_text()), identity)
    print(json.dumps({"status": "complete", "method": args.method, "rollouts": len(rows), "raw_dir": str(raw_dir)}))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    config = json.loads((ROOT / "configs/baselines.json").read_text())
    parser.add_argument("--method", choices=config["methods"], required=True)
    parser.add_argument("--python", default=sys.executable, help="Native baseline Python executable")
    parser.add_argument("--model-root", type=Path, default=ROOT / "models")
    parser.add_argument("--upstream-root", type=Path, default=ROOT / "external/baselines")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/data_stratified_900/manifest.csv")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data", type=Path, help="Directory containing the selected split's NPZ files")
    parser.add_argument("--motion", action="append", help="A fixed-split motion ID; repeat to evaluate a subset")
    parser.add_argument("--out", type=Path, default=ROOT / "results/baselines")
    args = parser.parse_args()
    if args.data is None:
        args.data = args.manifest.parent / args.split
    try:
        return run(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Baseline evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
