"""Portable, standard-library-only identities and raw-result checks."""
from __future__ import annotations

import collections
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {
    "clean": dict(dof_vel_noise=0.0, dof_vel_delay=0, imu_noise=False, full_real=False, push=None, use_npz_ref=True),
    "noisy": dict(dof_vel_noise=0.20, dof_vel_delay=1, imu_noise=True, full_real=False, push=None, use_npz_ref=True),
}
IDENTITY_FIELDS = {
    "method", "protocol", "condition", "split", "motion_id", "class", "evaluation_seed",
    "checkpoint_sha256", "code_sha256", "data_sha256", "manifest_sha256",
}
META_FIELDS = {"motion_id", "seed", "support_foot", "T", "single_window"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_split_manifest(path: Path, split: str) -> list[dict]:
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = read_json(path)
        rows = data["manifest"] if isinstance(data, dict) else data
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    seen = set()
    selected = []
    for row in rows:
        mid = row.get("motion_id", row.get("motion"))
        if not isinstance(mid, str) or not re.fullmatch(r"(?:left|right)_[0-9]+", mid):
            raise ValueError(f"Invalid motion ID in manifest: {mid!r}")
        if mid in seen:
            raise ValueError(f"Repeated motion ID across or within splits: {mid}")
        seen.add(mid)
        if row.get("split") not in ("train", "val", "test"):
            raise ValueError(f"Missing/invalid split for {mid}")
        if not re.fullmatch(r"P[0-2]S[0-2]", str(row.get("class", ""))):
            raise ValueError(f"Missing/invalid recorded class for {mid}; classes are never recomputed")
        if row["split"] == split:
            selected.append(dict(motion_id=mid, **{"class": row["class"]}, split=split))
    n = 720 if split == "train" else 90
    counts = collections.Counter(row["class"] for row in selected)
    if len(selected) != n or len(counts) != 9 or set(counts.values()) != {n // 9}:
        raise ValueError(f"Expected {split}={n}, nine classes x {n // 9}; got {dict(counts)}")
    return sorted(selected, key=lambda row: row["motion_id"])


def load_checksums(path: Path) -> dict[str, str]:
    checksums = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        name = name.strip().removeprefix("*").removeprefix("./")
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or name in checksums:
            raise ValueError("Malformed or duplicated dataset checksum entry")
        checksums[name] = digest
    return checksums


def finite_json(value, path="value") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Nonfinite number at {path}")
    if isinstance(value, dict):
        for key, item in value.items():
            finite_json(item, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            finite_json(item, f"{path}[{index}]")


def validate_metrics(metrics: dict, motion_id: str, seed: int) -> None:
    schema = read_json(Path(__file__).with_name("metric_schema.json"))
    missing = set(schema) - set(metrics)
    if missing:
        raise ValueError(f"Missing complete outcome metrics: {sorted(missing)}")
    for name, kind in schema.items():
        value = metrics[name]
        valid = ((kind == "bool" and type(value) is bool) or
                 (kind == "int" and type(value) is int) or
                 (kind == "float" and type(value) in (int, float)) or
                 (kind == "str" and isinstance(value, str)) or
                 (kind == "list" and isinstance(value, list)))
        if not valid:
            raise ValueError(f"Invalid metric type for {name}: expected {kind}")
    finite_json(metrics, "metrics")
    if metrics["motion_id"] != motion_id or metrics["seed"] != seed:
        raise ValueError("Metric motion/seed identity mismatch")
    window = metrics["single_window"]
    if len(window) != 2 or not all(type(v) is int for v in window) or not 0 <= window[0] < window[1] <= metrics["T"]:
        raise ValueError("Invalid reference single-support window")
    sustained = not metrics["fell"] and metrics["hop_count"] == 0 and not metrics["swing_touched"]
    if metrics["success_sustained"] != sustained:
        raise ValueError("Inconsistent sustained single-leg outcome")
    if metrics["track_fail"] != (metrics["track_Epos"] > 500.0):
        raise ValueError("Inconsistent tracking gate")
    if metrics["success"] != (sustained and not metrics["track_fail"]):
        raise ValueError("Inconsistent Perfect outcome")
    if metrics["hop_count"] < 0 or metrics["support_foot"] not in ("L", "R"):
        raise ValueError("Invalid hop count/support foot")


def classify(metrics: dict) -> dict[str, bool]:
    perfect, failure = metrics["success"], metrics["fell"]
    marginal = not perfect and not failure
    touch, hop = metrics["swing_touched"], metrics["hop_count"] > 0
    drift = marginal and metrics["success_sustained"] and metrics["track_fail"]
    return dict(Perfect=perfect, Marginal=marginal, Failure=failure, success=perfect,
                recovery=marginal and not drift, drift=drift, fall=failure,
                tracking_fail=metrics["track_fail"], touchdown=marginal and touch,
                hop=marginal and hop, both=marginal and touch and hop,
                touchdown_only=marginal and touch and not hop,
                hop_only=marginal and hop and not touch,
                other_marginal=marginal and not touch and not hop)


def validate_raw(record: dict, expected_identity: dict | None = None) -> None:
    if record.get("schema_version") != 1 or not isinstance(record.get("identity"), dict):
        raise ValueError("Unknown raw envelope schema")
    identity = record["identity"]
    if not IDENTITY_FIELDS <= set(identity):
        raise ValueError(f"Missing raw identity fields: {sorted(IDENTITY_FIELDS - set(identity))}")
    if expected_identity is not None and identity != expected_identity:
        raise ValueError("Existing raw identity differs; choose a separate output directory")
    if identity["protocol"] not in ("benchmark-v1", "ablation-v1") or identity["condition"] not in CONDITIONS:
        raise ValueError("Unknown metric/noise protocol")
    if type(identity["evaluation_seed"]) is not int or identity["evaluation_seed"] < 0:
        raise ValueError("Evaluation seed must be a nonnegative integer")
    if identity["split"] not in ("val", "test", "train") or not re.fullmatch(r"P[0-2]S[0-2]", identity["class"]):
        raise ValueError("Invalid split/class identity")
    for key in ("checkpoint_sha256", "code_sha256", "data_sha256", "manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(identity[key])):
            raise ValueError(f"Invalid SHA256 in {key}")
    validate_metrics(record["metrics"], identity["motion_id"], identity["evaluation_seed"])
    if identity["protocol"] == "benchmark-v1":
        contact = record["metrics"].get("contact_protocol")
        expected_contact = {
            "version": "foot_world_plane_normal_force_v1",
            "sample_phase": "post_policy_inference_pre_actuation_live_mjdata_after_mj_forward",
            "integration_state_preservation": "mjSTATE_INTEGRATION_saved_and_restored_around_metric_mj_forward",
        }
        if not isinstance(contact, dict) or any(contact.get(key) != value for key, value in expected_contact.items()):
            raise ValueError("benchmark-v1 requires the unified live foot-ground contact protocol")
        if not {"foot-foot", "foot-shin", "foot-other_non_ground"} <= set(contact.get("excluded_contacts", [])):
            raise ValueError("benchmark-v1 must exclude self/non-ground contacts")
        if not re.fullmatch(r"[0-9a-f]{64}", str(record["metrics"].get("contact_trace_sha256", ""))):
            raise ValueError("benchmark-v1 requires the actual contact-force trace hash")
    finite_json(record)
    if "categories" in record and record["categories"] != classify(record["metrics"]):
        raise ValueError("Stored categories disagree with complete raw metrics")


def summarize(records: list[dict]) -> dict:
    if not records:
        raise ValueError("Cannot summarize an empty evaluation")
    for record in records:
        validate_raw(record)
    seen = {(r["identity"]["motion_id"], r["identity"]["evaluation_seed"]) for r in records}
    if len(seen) != len(records):
        raise ValueError("Duplicate motion/seed records")
    categories = [classify(record["metrics"]) for record in records]
    counts = {key: sum(row[key] for row in categories) for key in categories[0]}
    if sum(counts[key] for key in ("Perfect", "Marginal", "Failure")) != len(records):
        raise ValueError("Outcome tiers do not partition the evaluation")
    numeric = [name for name, value in records[0]["metrics"].items()
               if name not in META_FIELDS and isinstance(value, (int, float))]
    return {
        "N": len(records), "counts": counts,
        "rates_percent": {key: 100 * value / len(records) for key, value in counts.items()},
        "metric_means": {key: statistics.fmean(float(record["metrics"][key]) for record in records) for key in numeric},
    }
