# Checkpoint selection and evaluation

Run these commands from the repository root in the CPU evaluation environment.
Training is not required to evaluate a supplied `.pt`. Install the documented
evaluation dependencies, download the fixed dataset with `python download_data.py`,
and keep the tracked `manifest.csv` and `SHA256SUMS` beside it. Training uses only
train720, checkpoint selection uses only val90, and final reports use test90.
Class labels are read from the saved manifest, never reconstructed from rounded
pose metadata.

## Two explicitly versioned protocols

| Name | Intended use | Frozen kernel |
|---|---|---|
| `benchmark-v1` (default evaluation) | The nine-method benchmark | Live foot-to-world-plane contact forces; self-collisions excluded; integration state preserved around metric-only `mj_forward` |
| `ablation-v1` | Historical DDC ablations and their multiseed repetitions | Original post-fix DDC ablation rollout and metrics; historical contact sampling is preserved |

The kernels are kept separately and checked against `eval/protocols.json`. Every
raw record includes the protocol name and complete code fingerprint. Results from
the two protocols must not be pooled. The original policy-observation and outcome
definitions are preserved within each protocol.

Both use clean or noisy observations:

- `clean`: no observation noise, no joint-velocity delay; default evaluation seed 0.
- `noisy`: joint-velocity noise of ±0.20 rad/s, one **0.5 ms physics-step** delay,
  and the original IMU OU/white-noise model; default evaluation seeds 0–9.
- Neither adds random action delay, pushes, or `full_real` perturbations.

These are evaluation seeds. Training seeds, run IDs and iteration numbers are read
from checkpoint metadata when present; a stripped checkpoint reports unknown values
as `null`, rather than guessing from its filename.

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
`--manifest` and `--checksums` locate relocated copies of the released files;
their exact SHA256 values are pinned, so exchanging validation and test labels is
rejected even if class counts remain balanced. All 90 split files must still match
their hashes. `--limit 1` runs a smoke check and
labels the raw identity `scope=smoke`; it is not a complete benchmark result.
`--k K` is shorthand for seeds 0 through K−1. A custom K is not the paper's noisy K10.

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

Structured trace metadata is stored as JSON strings in the NPZ, not pickle objects.
Resume is automatic and strict: model, data, manifest, condition, protocol, code,
runtime and requested trace settings must match. Every metric must be present and
finite. Existing traces are hash-checked. A mismatch fails instead of overwriting
an earlier experiment; use a new output directory for another experiment.

`eval/run_eval.py` is a compatibility entry point to this same evaluator. If no
`--out` is supplied it chooses a directory under `results/ddc/`. The old positional
`ddc_fullmetrics.py` shard/mean format is replaced by the same explicit options as
`tools/evaluate.py`; complete per-seed records are always retained.

## Select a checkpoint on validation data

Keep the checkpoints from one training run together, named `model_<step>.pt`.
No W&B account is required: selection operates on local checkpoint files. A missing
required candidate is an error; the candidate interval is never reduced to fit an
incomplete upload/download.
Before scoring, every available candidate on the coarse/fine grid is checked for
consistent embedded training seed, run ID and experiment configuration, expected
actor dimension, and iteration. Conflicting known metadata is rejected; absent
metadata remains unknown. Model bytes and metadata are checked again before each
score. The dry run performs these checks without starting rollouts.

```bash
python tools/select_checkpoint.py \
  --checkpoint-dir /path/to/one-training-run/checkpoints \
  --variant polygon_w20 --protocol ablation-v1 --workers 2 \
  --out results/selection/polygon_w20_seed42 --dry-run

# Remove --dry-run to evaluate candidates; this starts CPU evaluation, not training.
```

The historical selection procedure is fixed:

1. Full `polygon_w20` and `polygon_w20_no_mos`: 190k–400k, every 4k from 190k,
   plus 400k. Other named ablations start at 180k, every 4k through 400k.
2. Score each candidate on all val90 motions with noisy seeds 0–2 (K3).
3. Evaluate the top ten candidates' ±2k neighbors within the interval with K3.
4. Rank the combined candidates, then evaluate the top ten with seeds 0–9 (K10).
5. Select the highest success count; break ties by the smaller checkpoint step.

TEST results never enter ranking. Coarse K3 records can be reused when a candidate
reaches K10 because the seeds, model and numerical conditions are identical.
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

Repeat selection independently for each training seed. Do not choose the checkpoint
using test performance, average different checkpoints' best conditions, or pool
different training seeds into one method's 90-motion result.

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
within the same Marginal rollout, not necessarily in the same frame. A smoke run
requires the aggregator's explicit partial-results option and cannot be presented
as a full benchmark.

## Validation scope

The public orchestration is tested for strict identity/trace resume checks, finite
complete metrics, original class labels, contact-protocol identity, candidate-grid
completeness and deterministic selection tie-breaking. CPU rollout validation and
source fingerprints are recorded separately from any training claim. No new Isaac
training is implied by a passing evaluation check, and no expected paper count is
used as a selection or classification target.
