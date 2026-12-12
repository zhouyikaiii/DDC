#!/usr/bin/env python3
"""Plan the handed-off polygon_w20 run. Training requires an explicit --execute."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from check_training_data import validate_training_data

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "training/holosoma_baseline"
HANDOFF = SOURCE / "baseline_handoff.json"
# A new torchrun invocation assigns its own rank metadata. A new baseline run
# must not inherit a Python override or resume another W&B run implicitly.
# Authentication settings (for example WANDB_API_KEY) remain external and intact.
UNSET_ENV_KEYS = (
    "WORLD_SIZE", "RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_WORLD_SIZE",
    "PYTHON_EXEC", "WANDB_RUN_ID", "WANDB_RESUME",
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=ROOT / "data/data_stratified_900/train")
    result.add_argument("--gpus", default="0,1", help="Exactly two allocated CUDA device IDs or GPU UUIDs")
    result.add_argument("--torchrun", help="torchrun executable from the configured training environment")
    result.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    result.add_argument("--run-name", help="Defaults to polygon_w20, or polygon_w20_seed43/44")
    result.add_argument("--project", help="W&B project; defaults to the handoff value")
    result.add_argument("--execute", action="store_true", help="After source/data verification, actually start training")
    return result


def make_plan(args: argparse.Namespace, repo_root: Path = ROOT) -> dict:
    source = repo_root / "training/holosoma_baseline"
    handoff = json.loads((source / "baseline_handoff.json").read_text(encoding="utf-8"))
    training = handoff["training"]
    contract = training["environment_overrides"]
    gpus = [str(int(x.strip())) if x.strip().isdigit() else x.strip() for x in args.gpus.split(",")]
    if len(gpus) != training["world_size"] or len({gpu.lower() for gpu in gpus}) != len(gpus) or not all(
        re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9/-]+)", gpu) for gpu in gpus
    ):
        raise ValueError(f"This baseline requires {training['world_size']} distinct allocated GPU IDs")
    if args.seed not in (42, 43, 44):
        raise ValueError("Baseline training seed must be 42, 43, or 44")
    run_name = args.run_name or (contract["RUN_NAME"] if args.seed == 42 else f"{contract['RUN_NAME']}_seed{args.seed}")
    if args.seed != 42 and run_name == contract["RUN_NAME"]:
        raise ValueError("Seeds 43/44 require a run name distinct from the original polygon_w20")
    project = args.project if args.project is not None else contract["PROJECT"]
    if not run_name.strip() or not project.strip() or any(x in run_name + project for x in "\n\r\x00"):
        raise ValueError("Run name and project must be nonempty single-line values")
    torchrun = args.torchrun or shutil.which("torchrun")
    if torchrun:
        executable = Path(torchrun).expanduser()
        if not executable.is_absolute():
            located = shutil.which(str(executable))
            executable = Path(located) if located else executable
        torchrun = str(executable.absolute())
    data = args.data.expanduser().resolve()
    # All launch-contract keys are replaced explicitly; inherited shell defaults never select a dataset/run.
    overrides = dict(contract)
    overrides.update(
        CUDA_VISIBLE_DEVICES=",".join(gpus), DATA=str(data),
        TORCHRUN=torchrun or "<torchrun from the activated training environment>",
        SEED=str(args.seed), RUN_NAME=run_name, PROJECT=project, CKPT="",
        PYTHONPATH=str(source / "src/holosoma"),
    )
    if int(overrides["NUM_ENVS"]) != training["global_num_envs"] or int(overrides["ITERS"]) != training["target_iterations"]:
        raise ValueError("Handoff global environment count or iteration fields are inconsistent")
    if int(overrides["NUM_ENVS"]) // len(gpus) != training["num_envs_per_rank"]:
        raise ValueError("Handoff global/per-rank environment fields are inconsistent")
    command = ["bash", str(source / training["launcher"])]
    return {
        "mode": "execute_requested" if args.execute else "dry_run",
        "baseline": handoff["baseline"], "training_source": str(source),
        "verified_source_commit": handoff["verified_source_commit"],
        "world_size": len(gpus), "global_num_envs": training["global_num_envs"],
        "num_envs_per_rank": training["num_envs_per_rank"],
        "expected_training_motions": handoff["dataset"]["npz_file_count"],
        "environment_overrides": overrides, "environment_unset": list(UNSET_ENV_KEYS),
        "command": command, "working_directory": str(source),
        "shell_command": shlex.join([
            "env", *(part for key in UNSET_ENV_KEYS for part in ("-u", key)),
            *(f"{key}={value}" for key, value in overrides.items()), *command,
        ]),
        "training_started": False,
        "validation": "Not run by plan mode. --execute verifies frozen source and exact train720 before launch.",
        "environment_status": "Isaac/CUDA/runtime installation and GPU availability have not been validated by this plan.",
        "license_note": "The training launcher sets OMNI_KIT_ACCEPT_EULA=1 when executed. Users must handle the applicable NVIDIA installation/license requirements; dry-run does not set it.",
    }


def execute_plan(plan: dict, repo_root: Path = ROOT) -> int:
    executable = Path(plan["environment_overrides"]["TORCHRUN"])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("A runnable torchrun from the configured training environment is required; use --torchrun")
    from verify_training_source import verify_source

    source_check = verify_source(repo_root)
    if source_check.get("status") != "pass":
        raise ValueError("Training source verification did not pass")
    source = Path(plan["training_source"])
    data_check = validate_training_data(
        Path(plan["environment_overrides"]["DATA"]), source / "baseline_handoff.json",
        repo_root / "policy/robot_config.json", source,
    )
    if data_check.get("status") != "pass":
        raise ValueError("Training data verification did not pass")
    print(json.dumps({"source_verification": source_check, "training_data_verification": data_check}, indent=2), flush=True)
    environment = os.environ.copy()
    for key in UNSET_ENV_KEYS:
        environment.pop(key, None)
    environment.update(plan["environment_overrides"])
    return subprocess.run(plan["command"], cwd=plan["working_directory"], env=environment, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        plan = make_plan(args)
        print(json.dumps(plan, indent=2, ensure_ascii=False), flush=True)
        if not args.execute:
            return 0
        return execute_plan(plan)
    except (OSError, ValueError) as exc:
        print(f"Baseline launch refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
