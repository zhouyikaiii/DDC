#!/usr/bin/env python3
"""Check training package metadata and import resolution without starting Isaac."""
from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "torch": "2.7.0+cu128", "torchvision": "0.22.0+cu128", "torchaudio": "2.7.0+cu128",
    "isaacsim": "5.1.0.0", "isaaclab": "0.47.2", "numpy": "1.26.0",
    "scipy": "1.15.3", "numba": "0.59.1", "wandb": "0.22.0", "warp-lang": "1.10.0",
    "tyro": "1.0.14", "pydantic": "2.11.10", "tensordict": "0.13.0",
    "gymnasium": "1.2.0", "packaging": "23.0", "click": "8.1.7", "psutil": "5.9.8",
    "typing-extensions": "4.15.0",
}
KNOWN_METADATA_EXCEPTION = (
    "isaacsim-kernel 5.1.0.0 has requirement typing_extensions==4.12.2, "
    "but you have typing-extensions 4.15.0."
)


def main() -> int:
    errors = []
    if sys.version_info[:2] != (3, 11):
        errors.append("Python 3.11 is required")
    versions = {}
    for name, expected in EXPECTED.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = None
        versions[name] = actual
        if actual != expected:
            errors.append(f"{name}: expected {expected}, found {actual}")
    spec = importlib.util.find_spec("holosoma")
    package = ROOT / "training/holosoma_baseline/src/holosoma/holosoma"
    locations = list(spec.submodule_search_locations or []) if spec else []
    if not any(Path(location).resolve() == package.resolve() for location in locations):
        errors.append("holosoma does not resolve to this repository's training package")
    check = subprocess.run([sys.executable, "-m", "pip", "check"], text=True, capture_output=True, check=False)
    lines = [line.strip() for line in check.stdout.splitlines() if line.strip()]
    exceptions = [line for line in lines if line == KNOWN_METADATA_EXCEPTION]
    unexpected = [line for line in lines if line not in (KNOWN_METADATA_EXCEPTION, "No broken requirements found.")]
    errors.extend(unexpected)
    if check.returncode not in (0, 1) or (check.returncode != 0 and not lines):
        errors.append("pip check did not return a usable dependency report")
    if check.stderr.strip():
        errors.append(check.stderr.strip())
    result = {
        "status": "fail" if errors else ("pass_with_documented_metadata_exception" if exceptions else "pass"),
        "python": sys.version.split()[0], "versions": versions,
        "documented_metadata_exceptions": exceptions, "errors": errors,
        "scope": "Package metadata and source resolution only; no simulator/GPU initialization or training",
    }
    print(json.dumps(result, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
