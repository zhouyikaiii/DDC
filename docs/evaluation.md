# Checkpoint selection and evaluation

Run these commands from the repository root in the CPU evaluation environment.
Download the dataset with `python download_data.py`. Training uses train720,
checkpoint selection uses val90, and final reports use test90. Class labels
and split membership are defined in `data/data_stratified_900/manifest.csv`.

## Evaluation protocols

| Name | Use | Contact measurement |
|---|---|---|
| `benchmark-v1` (default evaluation) | The nine-method benchmark | Live foot-to-world-plane contact forces; self-collisions excluded; integration state preserved around metric-only `mj_forward` |
| `ablation-v1` | DDC ablation experiments | Absolute normal forces summed over all contacts involving foot bodies, including self-contacts; no additional metric synchronization pass |

The implementations and their hashes are listed in `eval/protocols.json`.
Every raw record identifies its protocol; aggregation requires a single protocol.

Both use clean or noisy observations:

- `clean`: no observation noise, no joint-velocity delay; default evaluation seed 0.
- `noisy`: joint-velocity noise of ±0.20 rad/s, one **0.5 ms physics-step** delay,
  and IMU OU/white noise; default evaluation seeds 0–9.
- Neither adds random action delay, pushes, or `full_real` perturbations.

These are evaluation seeds. Training seeds, run IDs and iteration numbers are read
from checkpoint metadata when present; missing values are recorded as `null`.

## Evaluate one checkpoint

```bash
python tools/evaluate.py \
  --pt policy/model_0262000.pt --protocol benchmark-v1 \
  --split test --condition clean --workers 2 \
  --save-traces --out results/ddc/benchmark-v1/clean

python tools/evaluate.py \
  --pt policy/model_0262000.pt --protocol benchmark-v1 \
  --split test --condition noisy --seeds 0,1,2,3,4,5,6,7,8,9 --workers 2 \
  --save-traces --out results/ddc/benchmark-v1/noisy
```

Use `--data-root /path/to/data_stratified_900` for an external dataset directory.
`--manifest` and `--checksums` locate relocated copies of the released metadata;
the metadata and all motion files must match their pinned hashes.
`--limit 1` runs one motion and labels the output `scope=smoke`.
`--k K` is shorthand for evaluation seeds 0 through K−1; noisy evaluation uses K10.

Workers are isolated processes. Each uses one numerical-library thread. The entry
point caps parallelism at 16, leaves two CPUs available where possible, and reserves
at least 4 GiB or 20% of host memory. A request above the current resource cap fails
with a suggested bound. Start with one or two workers on a shared machine.

The output directory contains:

```text
run.json                         protocol, code, model, data and runtime identity
raw/<motion_id>__seedN.json       every metric for one actual rollout
traces/<motion_id>__seedN.npz     optional trace, with SHA256 in the raw JSON
summary.json                     counts and complete numeric means for this request
completion.json                  written only after every requested rollout passes
```

Resume requires matching model, data, protocol, code, runtime and trace settings,
complete finite metrics, and valid trace hashes. Use a separate output directory
when changing these settings.

`eval/run_eval.py` accepts the same evaluation options and defaults to an output
directory under `results/ddc/` when `--out` is omitted.

## Select a checkpoint on validation data

Keep the checkpoints from one training run together, named `model_<step>.pt`.
The candidate grid must be complete. Candidate checks cover the embedded training
seed, run ID, experiment configuration, actor dimension, iteration and model hash.
Use `--dry-run` to check the inputs and preview the sweep.

```bash
python tools/select_checkpoint.py \
  --checkpoint-dir /path/to/one-training-run/checkpoints \
  --variant polygon_w20 --protocol ablation-v1 --workers 2 \
  --out results/selection/polygon_w20_seed42 --dry-run

# Remove --dry-run to evaluate candidates.
```

Selection procedure:

1. Full `polygon_w20` and `polygon_w20_no_mos`: 190k–400k, every 4k from 190k,
   plus 400k. Other named ablations start at 180k, every 4k through 400k.
2. Score each candidate on all val90 motions with noisy seeds 0–2 (K3).
3. Evaluate the top ten candidates' ±2k neighbors within the interval with K3.
4. Rank the combined candidates, then evaluate the top ten with seeds 0–9 (K10).
5. Select the highest success count; break ties by the smaller checkpoint step.

Selection uses validation results only. Coarse K3 records are reused when a
candidate reaches K10.
The output `selection.json` contains all stage rankings, `selected_step`,
`selected_sha256`, `selected_checkpoint`, and available training metadata.

After selection, evaluate **that same checkpoint** under both conditions:

```bash
SELECTED_PT=$(python -c 'import json; print(json.load(open("results/selection/polygon_w20_seed42/selection.json"))["selected_checkpoint"])')
python tools/evaluate.py --pt "$SELECTED_PT" --protocol ablation-v1 \
  --split test --condition clean --save-traces --out results/ablation/seed42/clean
python tools/evaluate.py --pt "$SELECTED_PT" --protocol ablation-v1 \
  --split test --condition noisy --save-traces --out results/ablation/seed42/noisy
```

Repeat selection and evaluation independently for each training seed.

## Generate reports from raw results

```bash
python tools/aggregate_results.py --input results/ddc/benchmark-v1/clean \
  --methods ddc --split test --condition clean --protocol benchmark-v1 \
  --out results/reports/ddc-clean
```

For the nine-method benchmark, provide the DDC and baseline result directories to
the same aggregator. It generates the tables, failure grid and pooled Marginal
both fraction from the same raw records. `Perfect=success`, `Failure=fell`, and
`Marginal=not success and not fell`; `both` means touchdown and hopping occurred
within the same Marginal rollout, not necessarily in the same frame. Use
`--allow-partial` to summarize smoke runs.
