#!/usr/bin/env python3
"""Select a local checkpoint on VAL only using the frozen ablation-v1 procedure."""
from __future__ import annotations

import argparse
import fcntl
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from protocol_io import atomic_json, now, object_sha256, read_json, sha256_file
from runner import checkpoint_information, evaluate_checkpoint, protocol_information, verified_split_inputs

VARIANTS = (
    "polygon_w20", "polygon_w20_no_future", "polygon_w20_no_ankle", "polygon_w20_no_knee",
    "polygon_w20_no_mos", "polygon_w20_no_jerk", "polygon_w20_no_ttb",
    "polygon_w20_actor_static", "polygon_w20_no_com_obs",
)
TRAINING_IDENTITY_KEYS = ("training_seed", "run_id", "embedded_config_sha256")


def check_training_identity(metadata: dict, known: dict) -> None:
    """Compare available embedded evidence; missing metadata is never inferred."""
    for key in TRAINING_IDENTITY_KEYS:
        value = metadata.get(key)
        if value is None:
            continue
        if key in known and known[key] != value:
            raise ValueError(f"Candidates belong to different training runs: {key} differs")
        known[key] = value


def candidate_metadata(inventory: dict[int, Path], variant: str) -> tuple[dict, dict]:
    low, _ = candidate_steps(variant)
    dimension = {"polygon_w20_no_future": 163, "polygon_w20_actor_static": 461,
                 "polygon_w20_no_com_obs": 459}.get(variant, 463)
    known, candidates = {}, {}
    for step, path in sorted(inventory.items()):
        if not (low <= step <= 400000 and (step == 400000 or (step - low) % 2000 == 0)):
            continue
        metadata = checkpoint_information(path)
        if metadata["step"] is not None and metadata["step"] != step:
            raise ValueError(f"Checkpoint filename and embedded step disagree: {path.name}")
        if metadata["actor_observation_dimension"] != dimension:
            raise ValueError(f"Checkpoint observation dimension does not match variant: {path.name}")
        check_training_identity(metadata, known)
        candidates[str(step)] = dict(metadata=metadata, checkpoint_sha256=sha256_file(path))
    return known, candidates


def candidate_steps(variant: str) -> tuple[int, list[int]]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation variant: {variant}")
    low = 190000 if variant in ("polygon_w20", "polygon_w20_no_mos") else 180000
    return low, sorted(set(range(low, 400001, 4000)) | {400000})


def checkpoint_inventory(directory: Path) -> dict[int, Path]:
    inventory = {}
    for path in sorted(Path(directory).glob("model_*.pt")):
        match = re.fullmatch(r"model_([0-9]+)\.pt", path.name)
        if match:
            step = int(match.group(1))
            if step in inventory:
                raise ValueError(f"Two checkpoint filenames represent step {step}")
            inventory[step] = path.resolve()
    return inventory


def require_candidates(inventory: dict[int, Path], steps: list[int], phase: str) -> None:
    missing = sorted(set(steps) - set(inventory))
    if missing:
        raise ValueError(f"Missing {phase} checkpoints: {missing}. Candidate ranges are never silently narrowed.")


def rank(scores: list[dict]) -> list[dict]:
    return sorted(scores, key=lambda score: (-score["success_count"], score["step"]))


def selection_schedule(variant: str, score, require) -> dict:
    """Pure schedule with injected scoring; callers always score VAL noisy only."""
    low, coarse = candidate_steps(variant)
    require(coarse, "coarse")
    scores3 = [score(step, 3, "coarse") for step in coarse]
    peaks = [row["step"] for row in rank(scores3)[:10]]
    fine = sorted({step + offset for step in peaks for offset in (-2000, 2000)
                   if low <= step + offset <= 400000} - set(coarse))
    require(fine, "fine")
    scores3.extend(score(step, 3, "fine") for step in fine)
    combined = rank(scores3)
    finalists = [row["step"] for row in combined[:10]]
    require(finalists, "K10 finalists")
    scores10 = rank([score(step, 10, "finalists") for step in finalists])
    return dict(variant=variant, protocol="ablation-v1", selection_split="val", condition="noisy",
                checkpoint_range=[low, 400000], coarse_steps=coarse, coarse_top10=peaks,
                fine_steps=fine, K3_ranked=combined, finalists=finalists, K10_ranked=scores10,
                selected_step=scores10[0]["step"], selected_sha256=scores10[0]["checkpoint_sha256"],
                ranking="VAL success_count descending, checkpoint step ascending for ties",
                test_used_for_selection=False)


def run_selection(args) -> dict:
    if args.protocol != "ablation-v1":
        raise ValueError("Historical ablation checkpoint selection requires --protocol ablation-v1")
    verified_split_inputs(args.manifest, args.checksums, "val")
    inventory = checkpoint_inventory(args.checkpoint_dir)
    low, coarse = candidate_steps(args.variant)
    require_candidates(inventory, coarse, "coarse")
    training_identity, candidate_info = candidate_metadata(inventory, args.variant)
    if args.dry_run:
        return dict(status="dry_run", variant=args.variant, protocol=args.protocol,
                    selection_split="val", checkpoint_range=[low, 400000], coarse_steps=coarse,
                    coarse_K=3, fine_offsets=[-2000, 2000], finalist_count=10, finalist_K=10,
                    test_used_for_selection=False, evaluation_started=False,
                    known_training_identity=training_identity,
                    candidate_metadata=candidate_info)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    code = protocol_information(args.protocol)
    identity = dict(protocol=args.protocol, variant=args.variant,
                    manifest_sha256=sha256_file(args.manifest), code_sha256=code["code_sha256"],
                    checksums_sha256=sha256_file(args.checksums),
                    selection_code_sha256=sha256_file(Path(__file__)),
                    known_training_identity=training_identity,
                    candidate_inventory_sha256=object_sha256(candidate_info))
    with (out / ".selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        context_path = out / "selection_context.json"
        if context_path.exists() and read_json(context_path) != identity:
            raise ValueError("Selection output belongs to a different protocol, variant, manifest, or selection code")
        atomic_json(context_path, identity)
        (out / "completion.json").unlink(missing_ok=True)

        def score(step, k, phase):
            expected = candidate_info[str(step)]
            if sha256_file(inventory[step]) != expected["checkpoint_sha256"]:
                raise ValueError("Candidate checkpoint changed after metadata preflight")
            current_metadata = checkpoint_information(inventory[step])
            if current_metadata != expected["metadata"]:
                raise ValueError("Candidate metadata changed after preflight")
            check_training_identity(current_metadata, training_identity)
            summary = evaluate_checkpoint(
                inventory[step], out / "candidates" / f"step{step:07d}", protocol="ablation-v1",
                split="val", condition="noisy", seeds=range(k), workers=args.workers,
                data_root=args.data_root, manifest=args.manifest, checksums=args.checksums,
                expected_obs_dim={"polygon_w20_no_future": 163, "polygon_w20_actor_static": 461,
                                  "polygon_w20_no_com_obs": 459}.get(args.variant, 463),
            )
            if summary["N"] != 90 * k or not summary["full_split"]:
                raise ValueError("Checkpoint selection requires all 90 validation motions for every evaluation seed")
            if summary["identity"]["step"] is not None and summary["identity"]["step"] != step:
                raise ValueError("Checkpoint filename and embedded step disagree")
            check_training_identity(summary["identity"], training_identity)
            if summary["identity"]["checkpoint_sha256"] != expected["checkpoint_sha256"]:
                raise ValueError("Evaluated checkpoint differs from preflight")
            row = dict(step=step, K=k, success_count=summary["counts"]["Perfect"], N=summary["N"],
                       checkpoint_sha256=summary["identity"]["checkpoint_sha256"])
            atomic_json(out / "scores" / f"{step:07d}_K{k}.json", dict(phase=phase, score=row, summary=summary))
            return row

        result = selection_schedule(args.variant, score,
                                    lambda steps, phase: require_candidates(inventory, steps, phase))
        result.update(identity=identity, selected_checkpoint=str(inventory[result["selected_step"]]), completed_at=now())
        selected_identity = read_json(out / "candidates" / f"step{result['selected_step']:07d}" / "summary.json")["identity"]
        result.update(training_seed=selected_identity["training_seed"], run_id=selected_identity["run_id"])
        atomic_json(out / "selection.json", result)
        atomic_json(out / "completion.json", dict(status="complete", selection_sha256=sha256_file(out / "selection.json"),
                                                  selected_step=result["selected_step"], finished_at=now()))
        return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="polygon_w20")
    parser.add_argument("--protocol", choices=("ablation-v1",), default="ablation-v1")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/data_stratified_900")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/data_stratified_900/manifest.csv")
    parser.add_argument("--checksums", type=Path, default=ROOT / "data/data_stratified_900/SHA256SUMS")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        import json
        print(json.dumps(run_selection(args), indent=2))
        return 0
    except (ValueError, OSError) as exc:
        print(f"Checkpoint selection failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
