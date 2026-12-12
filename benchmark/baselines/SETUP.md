# Baseline setup

The supported entry point is `python tools/run_baseline.py` from the repository
root. Follow [the baseline guide](../../docs/baselines.md) for model downloads,
pinned upstream revisions, native environments, sanity runs, and full evaluation.

The scripts in this directory implement policy-specific observations, action
ordering, and deployment loops. Their legacy diagnostic subcommands are not the
public benchmark entry point. The common runner selects the full-metric path and
records every completed rollout using the public raw schema.
