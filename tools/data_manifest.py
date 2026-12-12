"""Read and verify the released stratified motion set without re-binning metadata."""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import re
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "data/data_stratified_900"
MANIFEST_SHA256 = "dfa45de3f0e79e283307dc27dfc45aa35e7600566bb537d47e6e226a6f03c2ad"
CHECKSUMS_SHA256 = "34b58f3dc9815836268e0633cd23c3801c213c93f3ab549f3ea9d7a08af39854"
SPLIT_COUNTS = {"train": 720, "val": 90, "test": 90}
CLASSES = tuple(f"P{p}S{s}" for p in range(3) for s in range(3))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path = METADATA / "manifest.csv") -> dict:
    if sha256(path) != MANIFEST_SHA256:
        raise ValueError("The manifest differs from the released train/val/test split")
    with Path(path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {}
    for row in rows:
        mid = row["motion"]
        if not re.fullmatch(r"(?:left|right)_\d+", mid) or mid in by_id:
            raise ValueError(f"Invalid or duplicate motion ID: {mid}")
        if row["class"] not in CLASSES or row["split"] not in SPLIT_COUNTS:
            raise ValueError(f"Invalid split/class for {mid}")
        by_id[mid] = row
    for split, count in SPLIT_COUNTS.items():
        group = [x for x in rows if x["split"] == split]
        if len(group) != count or Counter(x["class"] for x in group) != Counter({c: count // 9 for c in CLASSES}):
            raise ValueError(f"Incorrect class membership for {split}")
    return by_id


def read_checksums(path: Path = METADATA / "SHA256SUMS") -> dict[str, str]:
    if sha256(path) != CHECKSUMS_SHA256:
        raise ValueError("The data checksum list differs from the released version")
    result = {}
    for line in Path(path).read_text().splitlines():
        digest, rel = line.split("  ", 1)
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not re.fullmatch(
            r"(?:train|val|test)/sample_(?:left|right)_\d+_mj\.npz", rel
        ) or rel in result:
            raise ValueError("Malformed or duplicate data checksum entry")
        result[rel] = digest
    expected = {f"{row['split']}/sample_{mid}_mj.npz" for mid, row in read_manifest().items()}
    if set(result) != expected:
        raise ValueError("Checksum membership does not match the released manifest")
    return result


def verify_dataset(data_root: Path, splits=("train", "val", "test")) -> dict:
    data_root = Path(data_root).expanduser().resolve()
    rows, checksums = read_manifest(), read_checksums()
    report = {}
    for split in splits:
        if split not in SPLIT_COUNTS:
            raise ValueError(f"Unknown split: {split}")
        members = {mid: row for mid, row in rows.items() if row["split"] == split}
        expected = {f"sample_{mid}_mj.npz" for mid in members}
        found = {p.name for p in (data_root / split).glob("*.npz")}
        if found != expected:
            raise ValueError(f"{split} file set differs: missing={sorted(expected-found)}, extra={sorted(found-expected)}")
        for name in sorted(expected):
            rel = f"{split}/{name}"
            if sha256(data_root / rel) != checksums[rel]:
                raise ValueError(f"Motion SHA256 mismatch: {rel}")
        report[split] = {"motions": len(expected), "classes": dict(sorted(Counter(x["class"] for x in members.values()).items()))}
    return {"status": "pass", "manifest_sha256": MANIFEST_SHA256,
            "checksums_sha256": CHECKSUMS_SHA256, "splits": report}
