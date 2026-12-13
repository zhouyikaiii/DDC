# Training the polygon_w20 baseline

The DDC training implementation is in
`training/holosoma_baseline/src/holosoma`.

## Configuration

The baseline is fixed by
[`baseline_handoff.json`](../training/holosoma_baseline/baseline_handoff.json),
from source commit `3c7c182f71780498528d4826d5fccf2580fdb1d5`.

| Setting | Value |
| --- | --- |
| Training motions | train720 |
| Experiment | `g1-29dof-wbt-fast-sac` / `polygon_w20` |
| GPUs | Two allocated GPUs |
| Environments | 8192 global; 4096 per GPU |
| Replay buffer | 384 |
| Iterations | 400000 |
| Training seed | 42 |
| Rank seed | Training seed + global rank |
| Checkpoints | Every 2000 iterations, starting at 150000 |
| Actor / critic inputs | 463 / 593 |
| Sampling | Start at frame zero; adaptive timestep sampling disabled |
| Training IMU OU | Disabled |
| Logging | W&B; video disabled |

Use `tools/train_baseline.py` to apply these settings. Saved per-rank
configurations report 4096 environments; W&B records the global 8192 before
rank allocation.

## 1. Create a separate training environment

Use Linux x86_64, a suitable NVIDIA driver, and a C/C++ build toolchain. The
IsaacSim pip distribution requires glibc 2.35 or newer. The training and CPU
MuJoCo evaluation environments are separate. Package versions are pinned in
`envs/train_constraints.txt` and `envs/train_environment.yml`.
See the [official IsaacLab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html)
for driver/platform and NVIDIA license requirements.
The training launcher sets `OMNI_KIT_ACCEPT_EULA=1`.

Run from the repository root, in a new environment:

```bash
conda env create -f envs/train_environment.yml
conda activate ddc_train
DDC_REPO_ROOT="$PWD"

python -m pip install 'pip==26.1.2' 'setuptools==80.10.2' wheel
python -m pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' \
  --extra-index-url https://pypi.nvidia.com
```

Install the pinned IsaacLab revision with its `flatdict` requirement set to
the available 4.1.0 package:

```bash
mkdir -p external
git clone https://github.com/isaac-sim/IsaacLab.git external/IsaacLab
git -C external/IsaacLab checkout --detach 3c6e67bb5c7ada942a6d1884ab69338f57596f77

python - <<'PY'
from pathlib import Path
p = Path('external/IsaacLab/source/isaaclab/setup.py')
s = p.read_text()
old, new = 'flatdict==4.0.1', 'flatdict==4.1.0'
if old in s:
    assert s.count(old) == 1
    p.write_text(s.replace(old, new))
else:
    assert new in s, 'Unexpected IsaacLab dependency metadata'
PY

export PIP_BUILD_CONSTRAINT="$DDC_REPO_ROOT/envs/train_build_constraints.txt"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
python -m pip install -c envs/train_constraints.txt \
  -e external/IsaacLab/source/isaaclab
python -m pip install -c envs/train_constraints.txt \
  -e training/holosoma_baseline/src/holosoma \
  numba tensordict gymnasium typing-extensions packaging click psutil
unset PIP_BUILD_CONSTRAINT
```

### Known dependency conflict

IsaacSim 5.1 declares `typing_extensions==4.12.2`, while `tyro==1.0.14`
requires `typing-extensions>=4.13.0`. This environment uses
`typing-extensions==4.15.0`, so pip reports an IsaacSim dependency warning.

Inspect the dependency report and check the installed versions:

```bash
python -m pip check
python envs/train_environment_check.py
python tools/verify_training_source.py
python training/holosoma_baseline/src/holosoma/holosoma/train_agent.py --help
```

`pip check` is expected to report the single typing-extensions mismatch above.
The focused check accepts only that exact exception, verifies the expected
versions and that `holosoma` resolves to this checkout, and fails on other
conflicts. Save the resolved `pip freeze`, GPU driver information, and IsaacLab
checkout with each run.

## 2. Download and verify the data

Download the G1 motion files:

```bash
python -m pip install -c envs/train_constraints.txt huggingface_hub
python download_data.py
python tools/check_training_data.py data/data_stratified_900/train
```

The training preflight verifies exactly 720 filenames and file contents, array
dimensions, names, frame rate, support-phase fields, and finite numeric values.
The train720 manifest SHA256 is
`7002a6ed027d19decad94ae8ee1253e85c42779ef5d15b399b47487b36d3553b`.
Its hash is computed over filename-sorted lines of
`<file SHA256><two spaces><filename><LF>`, encoded as UTF-8. Training uses
train720, checkpoint selection uses val90, and reporting uses test90.

## 3. Preview and run

Configure W&B authentication or set `WANDB_MODE=offline`. Preview the training
configuration:

```bash
python tools/train_baseline.py --gpus 0,1 \
  --data "$PWD/data/data_stratified_900/train"
```

To start training, add `--execute`:

```bash
python tools/train_baseline.py --gpus 0,1 \
  --data "$PWD/data/data_stratified_900/train" --execute
```

Choose the two GPUs allocated to the run. `torchrun` is resolved from the active
environment, or supplied with `--torchrun /path/to/torchrun`. The launcher
validates source and data, resets rank/resume variables, and starts from scratch.

Additional seeds use `--seed 43` or `--seed 44`. Their default run names are
`polygon_w20_seed43` and `polygon_w20_seed44`; keep each run's outputs separately.

## 4. Select and evaluate checkpoints

Training saves the resolved configuration, `.pt` checkpoints and logs in the
configured output directory. Follow the [evaluation guide](evaluation.md) to
select a checkpoint on val90 and evaluate it on test90 under clean and noisy
conditions.

The released reference checkpoint is from step 262000; training runs to 400000.
It contains actor and observation-normalizer state. Full training checkpoints
also contain critic and optimizer state.
