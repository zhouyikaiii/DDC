<a href="https://www.pku.edu.cn/"><img src="assets/pku_logo.png" alt="Peking University" width="90" align="right"/></a>

# A Change of Frame Makes Balance Observable: Distillation-Free Humanoid Single-Leg Stance

**DDC (Deployable Dynamic-CoM)** — a unified policy and a method-agnostic sim2sim benchmark for humanoid single-leg balance.

**Yikai Zhou, Xingyun Wang, Jieming Cui, Bozhou Chen, Yikai Fan, Yixin Zhu\*, Wenxin Li\***<br>
[Peking University](https://www.pku.edu.cn/) &nbsp;·&nbsp; <sup>\*</sup>Corresponding authors (`yixin.zhu@pku.edu.cn`, `lwx@pku.edu.cn`)

📄 Paper: [arXiv:2608.00500](https://arxiv.org/abs/2608.00500) &nbsp;·&nbsp; 🌐 Project page: [estoil.github.io/DDC](https://estoil.github.io/DDC/) &nbsp;·&nbsp; 📺 Video: [YouTube](https://www.youtube.com/watch?v=ue3DhT5B3mU)

![DDC holds clean single-leg balance across 90 stratified poses and transfers to a real Unitree G1](assets/fig_teaser.png)

[![DDC on a real Unitree G1 — single-leg balance across distinct poses (click to watch)](assets/video_thumb.jpg)](https://www.youtube.com/watch?v=ue3DhT5B3mU)

▶️ Watch the full video on [YouTube](https://www.youtube.com/watch?v=ue3DhT5B3mU).

Unified humanoid policies track dances, runs, and backflips, yet stumble on a simple demand: staying
balanced on one leg. DDC is the first single-leg-balance policy to deploy **directly on a real Unitree
G1 without teacher–student distillation**. Its key idea is a *deployable* dynamic-CoM observation: the
capture point (xCoM) — the center of mass extrapolated by its velocity — expressed **relative to the
support foot**, so the base linear velocity (which no on-board humanoid sensor can measure) cancels
exactly and the balance signal becomes reconstructible from encoders + IMU alone. It is paired with a
reward library translated term-by-term from human postural-control science (margin of stability,
time-to-boundary, ankle→knee→hip hierarchy, jerk), and trained by asymmetric FastSAC with a privileged
critic.

![DDC method overview: an asymmetric actor–critic where the deployable actor sees a support-relative dynamic-CoM state and a human-science reward library shapes balance](assets/fig1_overview.png)

The same trained actor runs **directly on a real Unitree G1** (no distillation):

![DDC deployed on a real Unitree G1, holding single-leg balance across distinct poses](assets/fig_realrobot_montage.png)

This repository provides the complete **released motions → DDC training → validation
checkpoint selection → MuJoCo evaluation → result tables** workflow. It also
includes adapters for eight released general motion policies. Training and
CPU evaluation use separate environments.

## Pipeline

| Stage | Entry point | Guide |
| --- | --- | --- |
| Download and verify train720 / val90 / test90 | `download_data.py` | [Data](data/README.md) |
| Train the full `polygon_w20` baseline | `tools/train_baseline.py` | [Training](docs/training.md) |
| Select a checkpoint using validation data | `tools/select_checkpoint.py` | [Selection and evaluation](docs/evaluation.md) |
| Evaluate a DDC checkpoint | `tools/evaluate.py` | [Evaluation](docs/evaluation.md) |
| Prepare eight baseline models and harnesses | `tools/prepare_baselines.py` | [Baselines](docs/baselines.md) |
| Evaluate a released baseline policy | `tools/run_baseline.py` | [Baselines](docs/baselines.md) |
| Generate tables, failure grid and pooled counts | `tools/aggregate_results.py` | [Result files](#result-files) |

The training implementation is included, pinned to verified source commit
`3c7c182f71780498528d4826d5fccf2580fdb1d5`. The reproduction configuration is
**train720, two GPUs, 8192 global environments, buffer384, 400000 iterations**.
The launcher supplies these settings explicitly. Source provenance and exact
file hashes are in `training/baseline_source_manifest.json`.

## Evaluate the released DDC checkpoint

Use Linux and Python 3.10 for the reference CPU evaluation environment:

```bash
conda create -n ddc_eval python=3.10.20
conda activate ddc_eval
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python download_data.py

# A one-motion smoke run; keep it separate from complete results.
python tools/evaluate.py --pt policy/model_0262000.pt \
  --protocol benchmark-v1 --split test --condition clean --limit 1 \
  --out results/smoke/ddc

# Complete clean evaluation: 90 motions, evaluation seed 0.
python tools/evaluate.py --pt policy/model_0262000.pt \
  --protocol benchmark-v1 --split test --condition clean --workers 2 \
  --save-traces --out results/benchmark/ddc
```

The included checkpoint contains the actor and observation normalizer. No Isaac
installation, training run, ONNX export or W&B account is required for DDC
MuJoCo evaluation. `--data-root` supports an existing dataset elsewhere. Workers
use one numerical-library thread each, with CPU and memory limits to leave
headroom for other applications.

## Train and select a checkpoint

First follow the isolated simulator installation in [docs/training.md](docs/training.md).
The repository includes the full training package and static robot resources.
The installation guide records the simulator versions and the known dependency
metadata exception; passing CPU checks is not a claim of a new GPU training run.

```bash
python tools/verify_training_source.py
python tools/check_training_data.py data/data_stratified_900/train

# Print the full command and configuration; this does not start training.
python tools/train_baseline.py --gpus 0,1 --data "$PWD/data/data_stratified_900/train"
# Add --execute to deliberately start training in the configured training environment.
```

Switch back to the CPU evaluation environment for checkpoint selection:

```bash
python tools/select_checkpoint.py \
  --checkpoint-dir /path/to/one-training-run/checkpoints \
  --variant polygon_w20 --protocol ablation-v1 --workers 2 \
  --out results/selection/seed42 --dry-run
```

Remove `--dry-run` to run the validation sweep. The selection procedure checks
for the complete checkpoint grid, evaluates val90 with K3, refines neighbors,
and reranks the top candidates with K10. Ties choose the earlier iteration.
`selection.json` records the chosen checkpoint and every stage. Test motions
never enter selection. See the [evaluation guide](docs/evaluation.md) for the
exact intervals and commands to evaluate the selected checkpoint.

## Evaluation protocols

| Protocol | Purpose | Contact measurement |
| --- | --- | --- |
| `benchmark-v1` | Current DDC + eight-baseline benchmark | Live foot-to-ground forces, self-contacts excluded, simulator integration state preserved |
| `ablation-v1` | Original DDC ablations and their additional training seeds | Preserved historical ablation kernel and contact timing |

Each raw record identifies its protocol. The numerical kernels and their hashes
are recorded in `eval/protocols.json`. Summaries reject mixed protocols.

For both protocols, `clean` disables observation noise and delay. `noisy` uses
joint-velocity noise ±0.20 rad/s, the original IMU OU/white-noise model, and
`dof_vel_delay=1`, meaning **one 0.5 ms physics step**. It is not a 20 ms control
frame. No random action delay is added. Clean uses seed 0 (K1); noisy uses seeds
0–9 (K10). These evaluation seeds are separate from the training seed.

Outcome tiers are computed from true physical state:

- **Perfect:** `success`.
- **Failure:** `fell`.
- **Marginal:** `not success and not fell`.

Within Marginal, touchdown means `swing_touched`, hop means `hop_count > 0`, and
both means the two events occurred in the same rollout. They need not occur in
the same frame. Continuous metrics include MoS, xCoM-out, tracking, slippage,
jerk and time to fall. Class labels come directly from the fixed split manifest,
not from rebinned or rounded pose metadata.

## Evaluate the eight general motion policies

The adapters cover **ProtoMotions, MOSAIC, SONIC, TWIST, GMT, OmniXtreme,
Humanoid-GPT Transformer and HoloMotion**. Some use the shared G1 plant;
others retain their native MuJoCo plant. All use the same test90 motions and
`benchmark-v1` outcome metric under clean K1, seed 0.

```bash
# Fetch pinned upstream commits and weights; verify every model's size and SHA256.
python tools/prepare_baselines.py --download

# After creating the native environments in docs/baselines.md:
python tools/run_baseline.py --method humanoid_gpt \
  --python /path/to/ddc-baseline-hgpt/bin/python --out results/benchmark/baselines
```

Use the appropriate interpreter for each method as documented in the
[baseline guide](docs/baselines.md). Models are stored under `models/` and
upstream checkouts under `external/baselines/`; neither is committed. Weights
and upstream revisions are fixed in `configs/baselines.json`.

Humanoid-GPT uses `pns_wo_priv216_trans.onnx`, `G1TrackTransformerInferFn`,
16-frame history and a history reset for every motion. OmniXtreme fixes Python,
NumPy, PyTorch and flow initial noise to seed 0 before every motion. Repeat it
in a separate output root to verify identical per-motion metrics.

## Result files

Evaluation writes one JSON per motion and evaluation seed, with the complete
metric set and identities for the model, motion, class, protocol, code and
runtime. DDC can also save rollout traces. Existing results are reused only
when their identities and contents pass validation; errors are not counted as
falls. Keep different checkpoints, conditions and training seeds in separate
output directories.

Once all nine clean test evaluations have completed:

```bash
python tools/aggregate_results.py \
  --input results/benchmark/ddc --input results/benchmark/baselines \
  --methods ddc,protomotions,mosaic,sonic,twist,gmt,omnixtreme,humanoid_gpt,holomotion \
  --protocol benchmark-v1 --split test --condition clean \
  --out results/benchmark/report
```

The report contains:

- `table2.csv` / `.md`: outcome counts, rates and balance metrics.
- `table_a4.csv` / `.md`: continuous metrics.
- `per_class.csv` / `.md` and `per_seed.csv` / `.md`.
- `figure3.json`: the 3×3 baseline failure-count and percentage matrices.
- `pooled_both.json`: exact numerator, denominator and pooled percentage.
- `summary.json`, `provenance.json` and `REPORT.md`.

All values come from those same raw records. The aggregator checks complete
90-motion coverage, class membership, hashes, finite metrics, unique motion/seed
pairs, and P+M+F totals. It asserts that the Figure 3 failure sum equals the eight
baseline rows' failure total. The both percentage pools policy-motion rollouts;
it does not average percentages across methods. Partial smoke runs require
`--allow-partial` and do not produce the full benchmark grid or pooled fraction.

## Repository structure

```text
configs/       pinned baseline model and upstream identities
data/         dataset manifest, checksums, license and downloader instructions
docs/         training, checkpoint selection and baseline evaluation guides
envs/         separate training and native baseline dependency specifications
eval/         DDC rollout, metrics, protocol kernels and raw validation
benchmark/    eight native/shared baseline adapters
policy/       released DDC actor and robot constants
robot/        shared G1 MuJoCo plant and meshes
training/     complete pinned Holosoma baseline implementation
tools/        data, training, selection, evaluation and aggregation entry points
tests/        source, launch, protocol, adapter and report checks
```

Generated runs, external models, logs and environment caches are excluded from
Git. [DEPLOYMENT.md](DEPLOYMENT.md) records the separate historical real-robot
stack; hardware deployment is outside the data-to-training-to-evaluation setup.

## Licensing and attribution

- Project code and released DDC policy: [Apache-2.0](LICENSE).
- Motions: [GPL-3.0](data/LICENSE), derived from AMS; see [data/NOTICE](data/NOTICE).
- Shared Unitree G1 plant: [BSD-3-Clause](robot/g1_29dof/LICENSE), with modifications
  described in [robot/g1_29dof/NOTICE](robot/g1_29dof/NOTICE).
- Vendored training code: original Holosoma licenses, notices and third-party
  attributions are preserved; see [training/NOTICE](training/NOTICE).
- External baseline code and weights retain their respective upstream licenses.

## Citation

Paper: **[arXiv:2608.00500](https://arxiv.org/abs/2608.00500)**

```bibtex
@article{zhou2026ddc,
  title   = {A Change of Frame Makes Balance Observable: Distillation-Free Humanoid Single-Leg Stance},
  author  = {Zhou, Yikai and Wang, Xingyun and Cui, Jieming and Chen, Bozhou and Fan, Yikai and Zhu, Yixin and Li, Wenxin},
  journal = {arXiv preprint arXiv:2608.00500},
  year    = {2026}
}
```

See also `CITATION.cff`. If you use the motion set, please **also** cite AMS (see `data/NOTICE`).
