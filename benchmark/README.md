# Baseline benchmark

Eight released motion-tracking policies use the fixed evaluation split and
`benchmark-v1` true-state outcome metrics. ProtoMotions, MOSAIC, SONIC, and
HoloMotion use the shared G1 MuJoCo plant. TWIST, GMT, OmniXtreme, and Humanoid-GPT
use their native deployment plants with the common contact and metric logger.

Use [`tools/run_baseline.py`](../tools/run_baseline.py), which checks model hashes,
upstream revisions, split membership, and motion content before launching the
appropriate native Python process. Each completed rollout is saved immediately
with its full metrics and input identity. Existing results are reused only when
the complete identity matches.

The protocol is clean, one rollout per motion, and evaluation seed 0. Observation
noise and random action delay are disabled. OmniXtreme retains its required flow
initial noise with a fixed seed. Humanoid-GPT uses the released Transformer and
resets its 16-frame history at each motion.

See [baseline installation and execution](../docs/baselines.md), the
[model and revision manifest](../configs/baselines.json), and [environment pins](../envs/).
Third-party model files and source repositories are downloaded separately under
their respective licenses.
