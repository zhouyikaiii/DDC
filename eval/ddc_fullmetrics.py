#!/usr/bin/env python3
"""Full-metric entry point; use the same flags as tools/evaluate.py.

Every seed is retained separately. The previous positional shard interface
averaged away raw outcomes and has been replaced by --workers/--out.
"""
from runner import main

if __name__ == "__main__":
    raise SystemExit(main())
