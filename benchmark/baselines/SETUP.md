# Baseline setup

The supported entry point is `python tools/run_baseline.py` from the repository
root. Follow [the baseline guide](../../docs/baselines.md) for model downloads,
pinned upstream revisions, native environments, sanity runs, and full evaluation.

The adapters implement policy-specific observations, action ordering and control
loops. The runner records the complete metrics for each rollout.
