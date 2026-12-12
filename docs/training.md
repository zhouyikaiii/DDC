# Training the polygon_w20 baseline

This guide starts from the released G1 motion files and trains the full DDC
baseline. The complete training implementation is included in
`training/holosoma_baseline/src/holosoma`; access to the source Gitee account is
not needed to install or run it.

## Configuration

The baseline is fixed by
[`baseline_handoff.json`](../training/holosoma_baseline/baseline_handoff.json),
from source commit `3c7c182f71780498528d4826d5fccf2580fdb1d5`.

| Setting | Value |
| --- | --- |
| Training motions | Original train720, with exact file hashes |
| Experiment | `g1-29dof-wbt-fast-sac` / `polygon_w20` |
| GPUs | Two allocated GPUs |
| Environments | 8192 global; 4096 per GPU |
| Replay buffer | 384 |
| Iterations | 400000 |
| Training seed | 42; additional runs may use 43 or 44 |
| Rank seed | Training seed + global rank |
| Checkpoints | Every 2000 iterations, starting at 150000 |
| Actor / critic inputs | 463 / 593 |
| Sampling | Start at frame zero; adaptive timestep sampling disabled |
| Training IMU OU | Disabled |
| Logging | W&B; video disabled |

The public launcher supplies these settings explicitly. The low-level source
launcher retains historical defaults for other experiments and is not the
public entry point. Saved per-rank configurations report 4096 environments;
W&B records the global 8192 before rank allocation. Training is not guaranteed
to be bitwise deterministic. The noisy MuJoCo test enables IMU noise separately
from the training randomization settings.

## 1. Create a separate training environment

Use Linux x86_64, a suitable NVIDIA driver, and a C/C++ build toolchain. The
IsaacSim pip distribution requires glibc 2.35 or newer. The training and CPU
MuJoCo evaluation environments are separate. The main simulator versions follow
the recorded training setup; these files are not a dump of the current server.
See the [official IsaacLab installation guide](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html)
for driver/platform and NVIDIA license requirements.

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

IsaacLab is an external dependency. Use the exact source revision recorded for
the training environment. The only setup change below replaces the invalid
`flatdict==4.0.1` requirement in that revision with the recorded 4.1.0 package.
It changes dependency metadata, not simulation or training code.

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

This installs the IsaacLab core used by the vendored simulator integration.
FastSAC is included in this repository; unrelated IsaacLab RL framework extras
and real-robot SDK extras are not needed. The pinned
[IsaacLab package metadata](https://github.com/isaac-sim/IsaacLab/blob/3c6e67bb5c7ada942a6d1884ab69338f57596f77/source/isaaclab/setup.py)
and this project's `src/holosoma/pyproject.toml` remain available for inspection.

### One explicit dependency-metadata exception

IsaacSim 5.1 declares `typing_extensions==4.12.2`, while the recorded
`tyro==1.0.14` used by this source requires `typing-extensions>=4.13.0`.
The installation above preserves tyro and uses `typing-extensions==4.15.0`.
Installing the training packages after IsaacSim therefore produces a warning
about that exact IsaacSim requirement. The stored training environment and
configuration-CLI checks provide evidence for this combination; a clean GPU
training run has not been performed as part of this release.

Do not treat arbitrary dependency errors as acceptable. Inspect the raw report
and run the focused metadata check:

```bash
python -m pip check
python envs/train_environment_check.py
python tools/verify_training_source.py
python training/holosoma_baseline/src/holosoma/holosoma/train_agent.py --help
```

`pip check` is expected to report the single typing-extensions mismatch above.
The focused check accepts only that exact exception, verifies the expected
versions and that `holosoma` resolves to this checkout, and fails on other
conflicts. It does not initialize IsaacSim or establish GPU/runtime compatibility.
Package sources and operating-system dependencies may change; preserve the
resolved `pip freeze`, GPU driver information, and IsaacLab checkout with each run.

## 2. Download and verify the data

The released motions already have the G1 training schema. No FBX or SMPL
conversion is required for this baseline.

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
`<file SHA256><two spaces><filename><LF>`, encoded as UTF-8. Training uses only
train720; checkpoint selection uses val90; reporting uses test90. Changing the
motion set requires a separately named experiment, not an edited baseline hash.

## 3. Preview and run

First configure W&B authentication for your own account, or use W&B's offline
mode (`WANDB_MODE=offline`). No credentials are part of this repository.
The command below prints the effective plan and does not start training:

```bash
python tools/train_baseline.py --gpus 0,1 \
  --data "$PWD/data/data_stratified_900/train"
```

To start the full run deliberately, use the same command with `--execute`:

```bash
python tools/train_baseline.py --gpus 0,1 \
  --data "$PWD/data/data_stratified_900/train" --execute
```

Choose the two GPUs allocated to the run; their IDs need not be 0 and 1.
`torchrun` is resolved from the active environment, or supplied with
`--torchrun /path/to/torchrun`. The wrapper validates source and data before
launch, resets inherited rank/resume variables, sets the baseline parameters,
and loads the training implementation from this repository. It starts from
scratch. An inherited `CKPT` cannot cause an accidental resume.

Additional seeds use `--seed 43` or `--seed 44`. Their default run names are
`polygon_w20_seed43` and `polygon_w20_seed44`; keep each run's outputs separately.
The low-level launcher sets NVIDIA's EULA acceptance variable on execution;
complete the applicable installation/license requirements before starting it.

## 4. Select and evaluate checkpoints

Training saves its resolved configuration, `.pt` checkpoints and logs under the
training package's configured output directory. Preserve the run configuration
and use the validation checkpoint-selection workflow in the
[evaluation guide](evaluation.md). Evaluate the selected checkpoint under both
clean and noisy conditions. Do not use test results to select a checkpoint.

The historical selected step was 262000, while a new baseline trains to 400000.
A newly trained policy is not expected to reproduce the released weights bit
for bit. The public reference checkpoint contains actor and normalizer state;
its file hash differs from the original full training checkpoint, which also
contains optimizer and critic state.

## Source and verification scope

The [source manifest](../training/baseline_source_manifest.json) records the
original commit/tree and source/release hashes. Training Python, numerical
configuration and robot assets retain the pinned source bytes. Public packaging
changes only remove machine-specific launcher paths and consolidate descriptive
documentation; the original and released identities are distinguished explicitly.
Third-party notices remain in `training/holosoma_baseline/`.

Source integrity, the exact train720 input, command construction, and the
configuration CLI are checked without training. The release does not claim a
fresh simulator installation, GPU training smoke test, convergence test, or
new multi-GPU training result.
