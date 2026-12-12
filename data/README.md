# Stratified single-leg motion data

The 900 G1 motion clips are hosted on
[Hugging Face](https://huggingface.co/datasets/zhouyikai/DDC-single-leg-balance).
Git contains the fixed split metadata and SHA256 checksums. Each NPZ has 249
frames at 50 Hz and 29 joint coordinates; these files are the training and
evaluation inputs, so no FBX or SMPL conversion is required.

From the repository root:

```bash
python -m pip install huggingface_hub
python download_data.py
# Validate an existing copy without network access:
python download_data.py --dest /path/to/data_stratified_900 --verify-only
# Download only the test split for evaluation:
python download_data.py --splits test
```

The downloader uses a pinned dataset revision and verifies every requested file
against the release checksums. It also verifies the fixed metadata. Downloads
with missing, extra or modified motions fail validation.

| Split | Motions | Motions per class | Purpose |
| --- | ---: | ---: | --- |
| train | 720 | 80 | Training |
| val | 90 | 10 | Checkpoint selection |
| test | 90 | 10 | Final evaluation |

Use `data_stratified_900/manifest.csv` for class and split membership. Classes
are never reconstructed from rounded pose metadata. The training launcher
also checks NPZ array shapes, frame rate, support fields and finite values;
see the [training guide](../docs/training.md).

The motions are derived from the AMS synthetic balance dataset and distributed
under GPL-3.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution and
the processing applied to the original data.
