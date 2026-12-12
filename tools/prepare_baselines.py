#!/usr/bin/env python3
"""Fetch or verify the pinned baseline weights and native harness checkouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def verify_weight(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size_bytes"]:
        raise ValueError(f"Missing or wrong-size model: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Model SHA256 mismatch: {path}")


def fetch_weight(path, spec):
    if path.exists():
        verify_weight(path, spec)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".download-", dir=path.parent)
    temporary = Path(temporary)
    try:
        request = urllib.request.Request(spec["download_url"], headers={"User-Agent": "DDC-model-download"})
        with os.fdopen(fd, "wb") as target, urllib.request.urlopen(request, timeout=120) as source:
            for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
                target.write(chunk)
        verify_weight(temporary, spec)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def verify_checkout(path, spec):
    if not path.is_dir() or git(path, "rev-parse", "HEAD") != spec["commit"]:
        raise ValueError(f"Missing or wrong upstream revision: {path}")
    if git(path, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"Upstream contains tracked changes: {path}")


def fetch_checkout(path, spec):
    if path.exists():
        verify_checkout(path, spec)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--no-checkout", spec["url"], str(path)], check=True)
    subprocess.run(["git", "-C", str(path), "checkout", "--detach", spec["commit"]], check=True)
    verify_checkout(path, spec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--methods", nargs="+", default=["all"])
    p.add_argument("--model-root", type=Path, default=ROOT / "models")
    p.add_argument("--upstream-root", type=Path, default=ROOT / "external" / "baselines")
    p.add_argument("--download", action="store_true", help="Download missing weights and clone missing upstreams")
    a = p.parse_args()
    try:
        specs = json.loads((ROOT / "configs/baselines.json").read_text())["methods"]
        methods = list(specs) if a.methods == ["all"] else a.methods
        if len(set(methods)) != len(methods) or not set(methods) <= set(specs):
            raise ValueError("Choose distinct method identifiers from configs/baselines.json, or all")
        for method in methods:
            spec = specs[method]
            for weight in spec["weights"]:
                path = a.model_root / weight["path"]
                print(f"{'Preparing' if a.download else 'Verifying'} {method}: {weight['name']}", flush=True)
                (fetch_weight if a.download else verify_weight)(path, weight)
            if "upstream" in spec:
                (fetch_checkout if a.download else verify_checkout)(a.upstream_root / method, spec["upstream"])
        print("All requested baseline model hashes and upstream revisions verified.")
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Baseline preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
