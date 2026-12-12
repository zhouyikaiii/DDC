# Released baseline evaluation

`benchmark-v1` evaluates released policies on the fixed 90-motion test split
(nine classes with ten motions each). Classes come directly from
`data/data_stratified_900/manifest.csv`; metadata values are never rebinned.
The runner also supports the fixed validation split. Test results must not guide
checkpoint selection.

The condition is **clean, K=1, seed=0**. Policies use their documented observation
representations. Outcome metrics use true physical state, foot-ground contact
only, and the same definitions. Native plants are retained where required by
the released deployment harness.

## Environments

Run `tools/run_baseline.py` with Python 3.10 or newer. Its `--python` option selects
the separate interpreter used by the adapter. Keep the four dependency sets in
separate environments.

| Native profile | Python | Methods | Requirements |
|---|---|---|---|
| shared | 3.10.20 | ProtoMotions, MOSAIC, SONIC, HoloMotion | `envs/baseline_shared.txt` |
| gmt | 3.10.20 | GMT, TWIST | `envs/baseline_gmt.txt` |
| omnixtreme | 3.8.20 | OmniXtreme | `envs/baseline_omnixtreme.txt` |
| hgpt | 3.12.13 | Humanoid-GPT | `envs/baseline_hgpt.txt` |

```bash
conda create -n ddc-baseline-shared python=3.10.20
conda run -n ddc-baseline-shared python -m pip install -r envs/baseline_shared.txt
conda create -n ddc-baseline-gmt python=3.10.20
conda run -n ddc-baseline-gmt python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
conda run -n ddc-baseline-gmt python -m pip install -r envs/baseline_gmt.txt
conda create -n ddc-baseline-omni python=3.8.20
conda run -n ddc-baseline-omni python -m pip install -r envs/baseline_omnixtreme.txt
conda create -n ddc-baseline-hgpt python=3.12.13
conda run -n ddc-baseline-hgpt python -m pip install -r envs/baseline_hgpt.txt
```

Evaluation is CPU-only and single-threaded. Actual Python and package versions
are recorded in every raw result. These requirements specify the numerical
runtime used for this protocol; platform wheel availability may differ. Isaac
and baseline training are not required. HoloMotion runs its upstream Warp
observation kernel on the CPU.

## Upstream repositories and weights

[`configs/baselines.json`](../configs/baselines.json) contains exact filenames,
sizes, SHA256 values, download URLs, and upstream commits. The source-dependent
methods require these revisions:

| Method | Upstream | Commit |
|---|---|---|
| GMT | [humanoid-general-motion-tracking](https://github.com/zixuan417/humanoid-general-motion-tracking) | `2a590de25a1eb08e47491977a738549c22f16e1f` |
| TWIST | [TWIST](https://github.com/YanjieZe/TWIST) | `42d8c134739eee51f28d7cc0ff72a86728afb8dc` |
| OmniXtreme | [OmniXtreme](https://github.com/Perkins729/OmniXtreme) | `6f2716d1b1d1132d513d86beb2193f5b18f11fcd` |
| Humanoid-GPT | [Humanoid-GPT](https://github.com/GalaxyGeneralRobotics/Humanoid-GPT) | `d5a8a5f4809760cafed6a75b97494ecf4b650408` |
| HoloMotion | [HoloMotion](https://github.com/HorizonRobotics/HoloMotion) | `71ab7e976de23aa9bb351030dd61b05426d3443c` |

ProtoMotions, MOSAIC, and SONIC require only their model files. Use ProtoMotions
**g1-bones-deploy** and the SONIC **root** encoder/decoder pair; `low_latency` has
different observation dimensions. HoloMotion uses its v1.4.0 motion tracker, with
KV cache initialized per motion and updated between steps.

Humanoid-GPT requires `pns_wo_priv216_trans.onnx`, SHA256
`82313c76869ca796395abf80ee4288cced424d25087e74e32f9ec739ff59c853`.
Its input is `[batch,16,136]`, using `G1TrackTransformerInferFn`. The MLP file
without `_trans` is not accepted.

The preparation tool downloads models into `models/` and checks out source
repositories under `external/baselines/`. Review upstream licenses before use.
Downloads are installed atomically only after size and SHA256 verification;
third-party weights are not bundled in this repository.

```bash
python tools/prepare_baselines.py --download
# Prepare selected methods only:
python tools/prepare_baselines.py --download --methods protomotions humanoid_gpt
# Verify existing assets without network downloads:
python tools/prepare_baselines.py
```

`--model-root`, `--upstream-root`, and `--upstream` support other storage layouts.
Upstream checkouts must have the pinned commit and no tracked modifications.
Runtime caches may be untracked. Motion conversion uses a unique temporary
directory and does not overwrite upstream model or motion files.

## Sanity run and complete split

Download the dataset using the main repository instructions. First run one
fixed-split motion through each adapter:

```bash
python tools/run_baseline.py --method protomotions \
  --python /path/to/ddc-baseline-shared/bin/python \
  --motion left_105 --out results/baseline-sanity
```

Method slugs are `protomotions`, `mosaic`, `sonic`, `twist`, `gmt`, `omnixtreme`,
`humanoid_gpt`, and `holomotion`. Use the interpreter profile from the table above.
This is a partial sanity run, not a complete benchmark result. It checks the
model-to-rollout-to-metrics path. A failure outcome is
valid; missing output, exceptions, or nonfinite metrics are execution errors and
are never counted as failed motions.

Omit `--motion` to evaluate all 90 motions:

```bash
python tools/run_baseline.py --method humanoid_gpt \
  --python /path/to/ddc-baseline-hgpt/bin/python --out results/baselines
```

Results are written to
`<out>/<method>/benchmark-v1/<split>/clean/raw/<motion_id>__seed0.json`.
Each record includes every metric field, class, model/data/code hashes, upstream
commit, runtime versions, and contact protocol/trace provenance. Existing raw is
reused only when the requested identity matches exactly. Use a new output
directory after changing code, models, data, or runtime. `adapter.log` contains
native process output.

To run all eight methods sequentially, set the location of the environments
created above. Run the controller from the modern DDC evaluation environment:

```bash
(
set -e
DDC_ENV_ROOT=/path/to/conda/envs
for method in protomotions mosaic sonic holomotion; do
  python tools/run_baseline.py --method "$method" \
    --python "$DDC_ENV_ROOT/ddc-baseline-shared/bin/python" \
    --out results/benchmark/baselines
done
for method in gmt twist; do
  python tools/run_baseline.py --method "$method" \
    --python "$DDC_ENV_ROOT/ddc-baseline-gmt/bin/python" \
    --out results/benchmark/baselines
done
python tools/run_baseline.py --method omnixtreme \
  --python "$DDC_ENV_ROOT/ddc-baseline-omni/bin/python" \
  --out results/benchmark/baselines
python tools/run_baseline.py --method humanoid_gpt \
  --python "$DDC_ENV_ROOT/ddc-baseline-hgpt/bin/python" \
  --out results/benchmark/baselines
)
```

The group stops if any adapter fails. The final nine-method aggregation rejects
any incomplete method; a failed adapter cannot silently reduce the test denominator.

For OmniXtreme, repeat the command in a second output root and compare the
`metrics` objects exactly. Python, NumPy, PyTorch, and flow `initial_noise` are
reseeded to zero before every motion. The flow noise is seeded, not replaced with
zero. Do not select seeds after inspecting outcomes.

## Aggregation and contacts

```bash
python tools/aggregate_results.py --input results/baselines \
  --out results/baseline-tables --split test --condition clean --protocol benchmark-v1 \
  --methods protomotions,mosaic,sonic,twist,gmt,omnixtreme,humanoid_gpt,holomotion
```

Add the DDC raw directory with another `--input` and include `ddc` in `--methods`
for the nine-method benchmark. Aggregation uses raw values; the adapters do not
encode expected outcome counts.

Foot-ground forces are sampled from the live rollout at the policy control
boundary. Metric synchronization preserves MuJoCo's integration state. Foot-foot
and other self contacts are excluded. Contact reconstruction in a fresh `MjData`
from saved positions and velocities is prohibited; the legacy
`fullmetrics_post.compute` therefore raises an error.

Perfect is `success`, Failure is `fell`, and Marginal is neither. Within Marginal,
touchdown means `swing_touched`, hop means `hop_count > 0`, and both means both
events occur within the same rollout, without requiring simultaneous events.
