#!/usr/bin/env python3
"""Public DDC evaluation entry point."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from runner import main

if __name__ == "__main__":
    raise SystemExit(main())
