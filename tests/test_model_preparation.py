"""Pinned downloads never publish corrupt bytes as usable model files."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare_baselines as P


class ModelPreparationTests(unittest.TestCase):
    def test_download_verification_and_existing_file_are_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source", root / "models/model.onnx"
            source.write_bytes(b"model fixture")
            spec = {"download_url": source.as_uri(), "size_bytes": source.stat().st_size,
                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
            P.fetch_weight(target, spec)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.write_bytes(b"changed bytes")
            with self.assertRaises(ValueError):
                P.fetch_weight(target, spec)
            self.assertEqual(target.read_bytes(), b"changed bytes")

    def test_bad_download_leaves_no_target_or_temporary_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, target = root / "source", root / "models/model.onnx"
            source.write_bytes(b"wrong content")
            spec = {"download_url": source.as_uri(), "size_bytes": source.stat().st_size, "sha256": "0"*64}
            with self.assertRaises(ValueError):
                P.fetch_weight(target, spec)
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
