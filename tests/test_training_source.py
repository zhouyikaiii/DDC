"""Source-integrity checks; fixtures never import or execute training code."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_training_source", REPO / "tools/verify_training_source.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


class TrainingSourceIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.payload = b"# unchanged source\nVALUE = 42\n"
        self.path = self.root / "module.py"
        self.path.write_bytes(self.payload)
        self.path.chmod(0o644)
        self.row = {"path": "module.py", "source_size": len(self.payload), "release_size": len(self.payload),
                    "source_sha256": hashlib.sha256(self.payload).hexdigest(),
                    "release_sha256": hashlib.sha256(self.payload).hexdigest(),
                    "git_blob_sha1": hashlib.sha1(b"blob " + str(len(self.payload)).encode()
                                                 + b"\0" + self.payload).hexdigest(),
                    "git_mode": "100644"}

    def tearDown(self):
        self.temp.cleanup()

    def test_real_pinned_source_is_valid(self):
        result = verify.verify_source(REPO)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["source_commit"], "3c7c182f71780498528d4826d5fccf2580fdb1d5")
        self.assertFalse(result["training_started"])

    def test_modified_bytes_are_rejected(self):
        self.path.write_bytes(self.payload.replace(b"42", b"43"))
        with self.assertRaisesRegex(ValueError, "SHA256/size mismatch"):
            verify._check_file(self.root, self.row)

    def test_missing_file_is_rejected(self):
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing vendored"):
            verify._check_file(self.root, self.row)

    def test_git_executable_mode_is_enforced(self):
        self.path.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "Executable mode"):
            verify._check_file(self.root, self.row)

    def test_same_bytes_at_symlink_are_rejected(self):
        target = self.root / "target.py"
        self.path.rename(target)
        self.path.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            verify._check_file(self.root, self.row)

    def test_extra_source_rejected_but_generated_cache_ignored(self):
        cache = self.root / "__pycache__"
        cache.mkdir()
        (cache / "module.cpython-311.pyc").write_bytes(b"cache")
        self.assertEqual(verify._check_extra_files(self.root, {"module.py"}), 1)
        (self.root / "injected.py").write_text("VALUE = 0\n")
        with self.assertRaisesRegex(ValueError, "Unexpected vendored file"):
            verify._check_extra_files(self.root, {"module.py"})

    def test_parent_traversal_is_rejected(self):
        for path in ("../module.py", "/module.py", "src/../module.py", "src//module.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                verify._check_file(self.root, {**self.row, "path": path})

    def test_changed_manifest_cannot_redefine_pin(self):
        target = self.root / verify.MANIFEST_PATH
        target.parent.mkdir(parents=True)
        source = json.loads((REPO / verify.MANIFEST_PATH).read_text())
        source["source_commit"] = "0" * 40
        target.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, "manifest differs"):
            verify.verify_source(self.root)


if __name__ == "__main__":
    unittest.main()
