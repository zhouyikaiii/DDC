#!/usr/bin/env bash
# Baseline handoff launcher. Prints a plan unless --execute is explicitly supplied.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${PYTHON:-python3}" "$SCRIPT_DIR/../tools/train_baseline.py" "$@"
