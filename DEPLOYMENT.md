# Actor export and deployment scope

The public pipeline covers the released motion data, DDC training, validation
checkpoint selection, and MuJoCo evaluation. Hardware deployment uses a separate
runtime and is not an executable stage of this repository.

## Export the full DDC actor

The exporter accepts the full baseline's 463-dimensional observation and
produces 29 actions. Run it in the CPU evaluation environment, with `onnx` and
`onnxruntime` installed:

```bash
python -m pip install onnx onnxruntime
python eval/export_onnx.py --pt policy/model_0262000.pt --out outputs/actor.onnx
```

The script loads actor and observation-normalizer state from the checkpoint;
it does not need IsaacSim or the training runtime. It tests the exported graph
against the NumPy policy on 64 fixed random observations, rejects nonfinite
values, and requires maximum absolute action error below `1e-4`. A failed check
exits with an error and does not replace the requested output file. This is a
numerical tolerance check, not a claim of bitwise equality across runtimes.

This ONNX contains only the actor and normalization (`observations -> actions`).
It does not contain motion reference data, robot-control metadata, DDS transport,
or a hardware controller. The 163/459/461-dimensional ablation actors are outside
this exporter's supported input contract.

## Historical hardware deployment

The reported Unitree G1 experiments used a separate Holosoma inference branch,
robot SDK, and a per-motion ONNX export with the reference motion embedded.
The generic actor ONNX above is not a replacement for that deployment artifact.

The original two-process workflow used a MuJoCo simulator and policy controller
for sim2sim; in sim2real the robot supplied state to the controller. Those runtime
sources, SDK versions, per-motion exporter, and hardware configuration are not
vendored or verified by this release. The upstream
[Holosoma project](https://github.com/amazon-far/holosoma) provides framework
context, but its current interface must not be assumed to match the historical
deployment branch.

Before any separate hardware deployment, validate the observation/IMU frame,
joint order, PD gains, reference timing, and controller stop behavior with the
actual runtime and robot. MuJoCo benchmark success alone does not verify a
hardware-control stack.
