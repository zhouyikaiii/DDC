# ONNX actor export

The exporter accepts the full baseline's 463-dimensional observation and
produces 29 actions. Run it in the CPU evaluation environment, with `onnx` and
`onnxruntime` installed:

```bash
python -m pip install onnx onnxruntime
python eval/export_onnx.py --pt policy/model_0262000.pt --out outputs/actor.onnx
```

The script loads actor and observation-normalizer state from the checkpoint.
It tests the exported graph
against the NumPy policy on 64 fixed random observations, rejects nonfinite
values, and requires maximum absolute action error below `1e-4`. A failed check
exits with an error and does not replace the requested output file.

The ONNX interface is `observations -> actions`, including normalization.
G1 hardware deployment uses a separate [Holosoma](https://github.com/amazon-far/holosoma)
inference runtime, robot SDK and motion-reference packaging. Those components
are outside this repository.
