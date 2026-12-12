"""DDC rollout orchestration. Metric and physics kernels remain protocol snapshots."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import importlib.metadata
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

from protocol_io import (
    CONDITIONS, ROOT, atomic_json, classify, finite_json, load_checksums,
    load_split_manifest, now, object_sha256, read_json, sha256_file, summarize,
    validate_metrics, validate_raw,
)
sys.path.insert(0, str(ROOT / "tools"))
from data_manifest import read_manifest, read_checksums

THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "WBT_ORT_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
_CACHE = {}


def protocol_information(protocol: str) -> dict:
    registry = read_json(ROOT / "eval/protocols.json")
    if protocol not in registry:
        raise ValueError(f"Unknown protocol: {protocol}")
    files = registry[protocol]["files"]
    for relative, expected in files.items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Frozen {protocol} kernel was changed: {relative}")
    runtime_files = ("eval/runner.py", "eval/protocol_io.py", "eval/metric_schema.json", "eval/protocols.json",
                     "tools/data_manifest.py")
    hashes = dict(files)
    hashes.update({relative: sha256_file(ROOT / relative) for relative in runtime_files})
    kernel_dir = ROOT / ("eval" if protocol == "benchmark-v1" else "eval/protocols/ablation_v1")
    return dict(name=protocol, kernel_dir=str(kernel_dir), files=hashes, code_sha256=object_sha256(hashes))


def runtime_information() -> dict:
    packages = {}
    for name in ("numpy", "torch", "mujoco"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"Install the evaluation environment first; missing {name}") from exc
    return dict(python=platform.python_version(), machine=platform.machine(), system=platform.system(), packages=packages)


def worker_capacity(requested: int) -> int:
    if requested < 1:
        raise ValueError("workers must be positive")
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    cap = min(16, max(1, cpus - 2))
    memory = Path("/proc/meminfo")
    if memory.exists():
        values = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in memory.read_text().splitlines()}
        reserve = max(4 * 1024**3, int(values["MemTotal"] * 0.20))
        memory_cap = (values["MemAvailable"] - reserve) // (2 * 1024**3)
        if memory_cap < 1:
            raise ValueError("Insufficient memory headroom: leave at least 4 GiB / 20% for other applications")
        cap = min(cap, memory_cap)
    if requested > cap:
        raise ValueError(f"Requested {requested} workers exceeds current safe cap {cap}; reduce --workers")
    return requested


def asset_information(robot_xml: Path, robot_config: Path) -> dict:
    # All XML/mesh/static assets below the selected plant directory contribute to identity.
    hashes = {str(path.relative_to(robot_xml.parent)): sha256_file(path)
              for path in sorted(robot_xml.parent.rglob("*"))
              if path.is_file() and "__pycache__" not in path.parts and not path.name.endswith(".pyc")}
    if not hashes:
        raise ValueError("Robot asset directory is empty")
    return dict(xml_name=robot_xml.name, files=hashes, config_sha256=sha256_file(robot_config))


def checkpoint_information(path: Path) -> dict:
    """Read only metadata actually embedded in the checkpoint; never infer it from names."""
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state, normalizer = checkpoint["actor_state_dict"], checkpoint["obs_normalizer_state"]
    dimension = int(state["net.0.weight"].shape[1])
    if dimension not in (463, 461, 459, 163) or int(state["fc_mu.0.weight"].shape[0]) != 29:
        raise ValueError("Checkpoint does not contain a supported DDC actor")
    if normalizer["_mean"].numel() != dimension or normalizer["_std"].numel() != dimension:
        raise ValueError("Actor and observation normalizer dimensions disagree")
    for key, value in list(state.items()) + list(normalizer.items()):
        if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite checkpoint tensor {key}")
    config = checkpoint.get("experiment_config", {})
    training = config.get("training", {}) if isinstance(config, dict) else {}
    seed = training.get("seed")
    if seed is not None and type(seed) is not int:
        raise ValueError("Embedded training seed has an unexpected type")
    global_step, iteration = checkpoint.get("global_step"), checkpoint.get("iteration")
    if global_step is not None and iteration is not None and global_step != iteration:
        raise ValueError("Embedded global_step and iteration disagree")
    step = global_step if global_step is not None else iteration
    if step is not None and type(step) is not int:
        raise ValueError("Embedded checkpoint step has an unexpected type")
    run_path = checkpoint.get("wandb_run_path")
    run_id = run_path.rstrip("/").split("/")[-1] if isinstance(run_path, str) and run_path else None
    return dict(training_seed=seed, run_id=run_id, step=step, actor_observation_dimension=dimension,
                embedded_config_sha256=object_sha256(config) if config else None)


def raw_path(out: Path, identity: dict) -> Path:
    return out / "raw" / f"{identity['motion_id']}__seed{identity['evaluation_seed']}.json"


def verified_split_inputs(manifest: Path, checksums: Path, split: str) -> tuple[list[dict], dict]:
    """Paths can move; the published split and checksum bytes cannot change."""
    read_manifest(Path(manifest))
    digest_map = read_checksums(Path(checksums))
    return load_split_manifest(Path(manifest), split), digest_map


def read_existing(path: Path, identity: dict, out: Path) -> dict | None:
    if not path.exists():
        return None
    record = read_json(path)
    validate_raw(record, identity)
    if identity.get("save_trace"):
        trace = record.get("trace", {})
        relative = Path(trace.get("path", ""))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"Invalid trace path in {path}")
        trace_path = out / relative
        if not trace_path.is_file() or trace_path.stat().st_size != trace.get("size") or sha256_file(trace_path) != trace.get("sha256"):
            raise ValueError(f"Missing or changed trace for {path.name}")
    return record


def collect_worker_results(futures) -> list[dict]:
    records = []
    try:
        for future in as_completed(futures):
            records.append(future.result())
    except BaseException:
        # Do not continue hundreds of queued rollouts after a failed task or interruption.
        for future in futures:
            future.cancel()
        raise
    return records


def _rollout_worker(task: dict) -> dict:
    for key in THREAD_KEYS:
        os.environ[key] = "1"
    os.environ["WBT_EVAL_ROBOT_XML"] = task["robot_xml"]
    os.environ["WBT_EVAL_MOTION_DIR"] = task["motion_dir"]
    sys.path.insert(0, task["kernel_dir"])
    import numpy as np
    import torch
    import wbt_rollout as W
    import metrics as M
    from fast_policy import FastPolicy

    if Path(W.__file__).resolve().parent != Path(task["kernel_dir"]).resolve():
        raise ValueError("Mixed protocol modules in a worker; use a fresh process")
    identity = task["identity"]
    key = (identity["protocol"], identity["checkpoint_sha256"], identity["robot_sha256"])
    if _CACHE.get("key") != key:
        torch.set_num_threads(1)
        if not _CACHE:
            torch.set_num_interop_threads(1)
        if sha256_file(Path(task["checkpoint"])) != identity["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after planning")
        if protocol_information(identity["protocol"])["code_sha256"] != identity["code_sha256"]:
            raise ValueError("Evaluation code changed after planning")
        if object_sha256(asset_information(Path(task["robot_xml"]), Path(task["robot_config"]))) != identity["robot_sha256"]:
            raise ValueError("Robot assets changed after planning")
        policy = FastPolicy(task["checkpoint"], task["robot_config"])
        if policy.obs_dim not in (463, 461, 459, 163):
            raise ValueError(f"Unsupported DDC observation dimension {policy.obs_dim}")
        _CACHE.clear()
        _CACHE.update(key=key, policy=policy)
    if sha256_file(Path(task["motion_path"])) != identity["data_sha256"]:
        raise ValueError("Motion bytes changed after planning")
    W.MOTION_DIR = task["motion_dir"]
    start, started = time.monotonic(), now()
    log = W.run_rollout(_CACHE["policy"], identity["motion_id"], seed=identity["evaluation_seed"],
                        **CONDITIONS[identity["condition"]])
    for name, value in log.items():
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            raise ValueError(f"Nonfinite rollout trace field {name}")
    metrics = M.compute_metrics(log)
    validate_metrics(metrics, identity["motion_id"], identity["evaluation_seed"])
    record = dict(schema_version=1, identity=identity, metrics=metrics, categories=classify(metrics),
                  started_at=started, finished_at=now(), elapsed_seconds=time.monotonic() - start,
                  actor_observation_dimension=_CACHE["policy"].obs_dim)
    out = Path(task["out"])
    path = raw_path(out, identity)
    path.parent.mkdir(parents=True, exist_ok=True)
    if identity["save_trace"]:
        trace_path = out / "traces" / path.with_suffix(".npz").name
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = trace_path.with_name(f".{trace_path.name}.tmp.{os.getpid()}")
        # Encode structured metadata as JSON strings rather than pickle/object arrays.
        arrays = {name: (np.asarray(json.dumps(value, sort_keys=True)) if isinstance(value, dict) else value)
                  for name, value in log.items()}
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            os.replace(temporary, trace_path)
        finally:
            temporary.unlink(missing_ok=True)
        record["trace"] = dict(path=str(trace_path.relative_to(out)), size=trace_path.stat().st_size,
                               sha256=sha256_file(trace_path))
    validate_raw(record, identity)
    atomic_json(path, record)
    return record


def evaluate_checkpoint(
    checkpoint: Path, out: Path, *, protocol="benchmark-v1", split="test", condition="clean",
    seeds=None, workers=1, data_root=ROOT / "data/data_stratified_900",
    manifest=ROOT / "data/data_stratified_900/manifest.csv",
    checksums=ROOT / "data/data_stratified_900/SHA256SUMS",
    robot_xml=ROOT / "robot/g1_29dof/g1_29dof.xml", robot_config=ROOT / "policy/robot_config.json",
    limit=0, save_traces=False, expected_obs_dim=None,
) -> dict:
    if split not in ("val", "test") or condition not in CONDITIONS:
        raise ValueError("Evaluation accepts explicit val/test and clean/noisy only")
    seeds = list(range(1 if condition == "clean" else 10)) if seeds is None else list(seeds)
    if not seeds or len(seeds) != len(set(seeds)) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Evaluation seeds must be distinct nonnegative integers")
    if limit < 0 or limit > 90:
        raise ValueError("limit must be between 0 and 90")
    workers = worker_capacity(workers)
    checkpoint, out = Path(checkpoint).resolve(), Path(out).resolve()
    data_root, manifest, checksums = Path(data_root).resolve(), Path(manifest).resolve(), Path(checksums).resolve()
    robot_xml, robot_config = Path(robot_xml).resolve(), Path(robot_config).resolve()
    rows, digest_map = verified_split_inputs(manifest, checksums, split)
    all_motions = {row["motion_id"] for row in rows}
    files = {p.name for p in (data_root / split).glob("*.npz")}
    expected_files = {f"sample_{mid}_mj.npz" for mid in all_motions}
    if files != expected_files:
        raise ValueError(f"{split} motion files differ from the fixed manifest; missing={len(expected_files-files)}, extra={len(files-expected_files)}")
    actual_data = {}
    for row in rows:
        relative = f"{split}/sample_{row['motion_id']}_mj.npz"
        actual = sha256_file(data_root / relative)
        if digest_map.get(relative) != actual:
            raise ValueError(f"Motion does not match dataset SHA256SUMS: {relative}")
        actual_data[row["motion_id"]] = actual
    if limit:
        rows = rows[:limit]
    info, runtime = protocol_information(protocol), runtime_information()
    checkpoint_meta = checkpoint_information(checkpoint)
    if expected_obs_dim is not None and checkpoint_meta["actor_observation_dimension"] != expected_obs_dim:
        raise ValueError("Checkpoint observation dimension does not match the requested ablation variant")
    robot = asset_information(robot_xml, robot_config)
    common = dict(method="ddc", protocol=protocol, split=split, condition=condition,
                  checkpoint_sha256=sha256_file(checkpoint), code_sha256=info["code_sha256"],
                  metric_sha256=sha256_file(Path(info["kernel_dir"]) / "metrics.py"),
                  contact_protocol_sha256=sha256_file(ROOT / "eval/contact_protocol.py") if protocol == "benchmark-v1" else None,
                  manifest_sha256=sha256_file(manifest), checksums_sha256=sha256_file(checksums),
                  robot_sha256=object_sha256(robot), runtime_sha256=object_sha256(runtime),
                  condition_sha256=object_sha256(CONDITIONS[condition]), save_trace=bool(save_traces),
                  scope="smoke" if 0 < limit < 90 else "full", **checkpoint_meta)
    tasks = []
    for seed in seeds:
        for row in rows:
            identity = dict(common, motion_id=row["motion_id"], **{"class": row["class"]},
                            evaluation_seed=seed, data_sha256=actual_data[row["motion_id"]])
            tasks.append(dict(identity=identity, checkpoint=str(checkpoint), kernel_dir=info["kernel_dir"],
                              motion_dir=str(data_root / split), motion_path=str(data_root / split / f"sample_{row['motion_id']}_mj.npz"),
                              robot_xml=str(robot_xml), robot_config=str(robot_config), out=str(out)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = out / "run.json"
        if metadata.exists() and read_json(metadata)["identity"] != common:
            raise ValueError("Output directory belongs to a different model/protocol/condition; select a new --out")
        (out / "completion.json").unlink(missing_ok=True)
        atomic_json(metadata, dict(schema_version=1, identity=common, requested_seeds=seeds,
                                  motion_ids=[row["motion_id"] for row in rows], runtime=runtime,
                                  code=info["files"], robot=robot, started_at=now(), status="running"))
        records, pending = [], []
        for task in tasks:
            existing = read_existing(raw_path(out, task["identity"]), task["identity"], out)
            (records if existing is not None else pending).append(existing if existing is not None else task)
        for key in THREAD_KEYS:
            os.environ[key] = "1"
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                futures = [pool.submit(_rollout_worker, task) for task in pending]
                records.extend(collect_worker_results(futures))
        records.sort(key=lambda record: (record["identity"]["evaluation_seed"], record["identity"]["motion_id"]))
        if len(records) != len(tasks):
            raise ValueError("Incomplete evaluation")
        summary = summarize(records)
        summary.update(identity=common, evaluation_seeds=seeds, motion_count=len(rows),
                       full_split=(len(rows) == 90),
                       per_evaluation_seed={str(seed): summarize([r for r in records if r["identity"]["evaluation_seed"] == seed]) for seed in seeds},
                       per_class={c: summarize([r for r in records if r["identity"]["class"] == c]) for c in sorted({r["identity"]["class"] for r in records})})
        atomic_json(out / "summary.json", summary)
        completion = dict(status="complete", finished_at=now(), raw_count=len(records),
                          summary_sha256=sha256_file(out / "summary.json"), identity=common)
        atomic_json(out / "completion.json", completion)
        metadata_value = read_json(metadata)
        metadata_value.update(status="complete", finished_at=completion["finished_at"])
        atomic_json(metadata, metadata_value)
        return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a DDC checkpoint into complete per-motion/per-seed raw JSON.")
    parser.add_argument("--pt", type=Path, default=ROOT / "policy/model_0262000.pt")
    parser.add_argument("--protocol", choices=("benchmark-v1", "ablation-v1"), default="benchmark-v1")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), default="clean")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/data_stratified_900")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/data_stratified_900/manifest.csv")
    parser.add_argument("--checksums", type=Path, default=ROOT / "data/data_stratified_900/SHA256SUMS")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seeds", help="Comma-separated evaluation seeds (distinct, nonnegative)")
    group.add_argument("--k", type=int, help="Use seeds 0 through K-1; defaults: clean=1, noisy=10")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="Smoke only: first N of the fixed 90 motions; 0 means full split")
    parser.add_argument("--save-traces", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        seeds = [int(value) for value in args.seeds.split(",")] if args.seeds else (list(range(args.k)) if args.k is not None else None)
        summary = evaluate_checkpoint(args.pt, args.out, protocol=args.protocol, split=args.split,
                                      condition=args.condition, seeds=seeds, workers=args.workers,
                                      data_root=args.data_root, manifest=args.manifest, checksums=args.checksums,
                                      limit=args.limit, save_traces=args.save_traces)
        print(json.dumps({"out": str(args.out.resolve()), "N": summary["N"], "counts": summary["counts"],
                          "protocol": args.protocol, "full_split": summary["full_split"]}, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2
