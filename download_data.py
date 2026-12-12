#!/usr/bin/env python3
"""Download and verify the fixed DDC train720/val90/test90 dataset."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from tools.data_manifest import METADATA, SPLIT_COUNTS, verify_dataset

HF_REPO = "zhouyikai/DDC-single-leg-balance"
HF_REVISION = "17668899428b3e31fbbc6cf32253cfcfeec71922"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=METADATA)
    parser.add_argument("--splits", nargs="+", choices=tuple(SPLIT_COUNTS), default=list(SPLIT_COUNTS))
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files without network access")
    parser.add_argument("--repo", default=os.environ.get("DDC_HF_REPO", HF_REPO), help="Optional dataset mirror; content hashes remain fixed")
    parser.add_argument("--revision", default=os.environ.get("DDC_HF_REVISION", HF_REVISION))
    args = parser.parse_args()
    try:
        if not args.verify_only:
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=args.repo, repo_type="dataset", revision=args.revision,
                              local_dir=args.dest, allow_patterns=[f"{s}/*.npz" for s in args.splits])
        print(json.dumps(verify_dataset(args.dest, args.splits), indent=2))
        return 0
    except (OSError, ValueError, ImportError) as exc:
        print(f"Dataset preparation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
