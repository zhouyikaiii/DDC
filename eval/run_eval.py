#!/usr/bin/env python3
"""Compatibility entry point for the complete per-rollout evaluator.

The output is now a directory of raw JSON and summaries. Use --protocol
ablation-v1 explicitly to reproduce the historical ablation experiment.
"""
from pathlib import Path
import sys

from runner import main


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if "--out" not in arguments and not any(value.startswith("--out=") for value in arguments):
        def option(name, default):
            for index, value in enumerate(arguments):
                if value == name:
                    return arguments[index + 1]
                if value.startswith(name + "="):
                    return value.split("=", 1)[1]
            return default
        root = Path(__file__).resolve().parents[1]
        protocol = option("--protocol", "benchmark-v1")
        condition = option("--condition", "clean")
        split = option("--split", "test")
        checkpoint = Path(option("--pt", "model_0262000.pt")).stem
        arguments += ["--out", str(root / "results" / "ddc" / protocol / checkpoint / split / condition)]
    raise SystemExit(main(arguments))
