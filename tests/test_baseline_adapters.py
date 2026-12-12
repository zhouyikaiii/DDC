"""Baseline protocol guards that run without importing native policy frameworks."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_baseline as runner

spec = importlib.util.spec_from_file_location("baseline_result_io", ROOT / "benchmark/baselines/result_io.py")
result_io = importlib.util.module_from_spec(spec)
spec.loader.exec_module(result_io)


class BaselineProtocolTests(unittest.TestCase):
    def test_code_identity_tracks_runtime_dependencies_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = ["benchmark/baselines/adapter.py", "tools/run_baseline.py", "configs/baselines.json",
                     "eval/wbt_rollout.py", "eval/metrics.py", "eval/contact_protocol.py",
                     "eval/protocol_io.py", "eval/metric_schema.json", "eval/export_onnx.py"]
            for name in paths:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original content")
            original = runner.code_digest(root)
            (root / "eval/export_onnx.py").write_text("unrelated export change")
            self.assertEqual(runner.code_digest(root), original)
            (root / "eval/metrics.py").write_text("changed metric")
            self.assertNotEqual(runner.code_digest(root), original)

    def test_hgpt_model_is_transformer_with_required_history(self):
        method = json.loads((ROOT / "configs/baselines.json").read_text())["methods"]["humanoid_gpt"]
        self.assertEqual(method["weights"][0]["sha256"],
                         "82313c76869ca796395abf80ee4288cced424d25087e74e32f9ec739ff59c853")
        self.assertEqual(method["history_len"], 16)
        self.assertEqual(method["input_shape"], ["batch", 16, 136])

    def test_ambient_noise_seed_and_import_paths_are_overridden(self):
        poisoned = {"OMNI_SEED": "5", "OMNI_CLEAN": "0", "PROTO_DELAY": "1",
                    "PROTO_NOISE": "0.2", "WBT_DUMP_FLOG": "/unrelated/result.pkl",
                    "HGPT_POLICY_TYPE": "mlp", "HGPT_HISTORY_LEN": "1",
                    "PYTHONPATH": "/other/fork", "PYTHONHOME": "/other/env"}
        with patch.dict(os.environ, poisoned):
            env = runner.adapter_environment("humanoid_gpt", {"policy": {"path": "/model dir/trans.onnx"}},
                                             Path("/upstream directory"))
        self.assertEqual(env["PROTO_NOISE"], "0")
        self.assertEqual(env["PROTO_DELAY"], "0")
        self.assertEqual(env["OMNI_SEED"], "0")
        self.assertEqual(env["OMNI_CLEAN"], "1")
        self.assertEqual(env["HGPT_POLICY_TYPE"], "transformer")
        self.assertEqual(env["HGPT_HISTORY_LEN"], "16")
        self.assertEqual(env["HGPT_ONNX"], "/model dir/trans.onnx")
        self.assertEqual(env["HUMANOID_GPT_REPO"], "/upstream directory")
        self.assertNotIn("WBT_DUMP_FLOG", env)
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("/other/fork", env["PYTHONPATH"])

    def test_model_hash_mismatch_fails_before_policy_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "policy.onnx").write_bytes(b"wrong")
            method = {"weights": [{"name": "policy", "path": "policy.onnx", "size_bytes": 5,
                                    "sha256": "0" * 64}]}
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                runner.verify_models(method, root)

    def test_requested_motion_cannot_cross_fixed_split(self):
        with patch.object(runner, "load_split_manifest", return_value=[{"motion_id": "left_105", "class": "P0S0"}]):
            with self.assertRaisesRegex(ValueError, "fixed split"):
                runner.select_motions(Path("manifest.csv"), Path("data"), "test", ["not_in_test"])

    def test_native_writer_preserves_every_metric_and_rejects_nan(self):
        with tempfile.TemporaryDirectory(prefix="baseline raw ") as directory:
            root = Path(directory)
            request = root / "request.json"
            identity = {"motion_id": "left_105", "evaluation_seed": 0}
            request.write_text(json.dumps({"identities": {"left_105": identity}, "raw_dir": str(root / "raw"),
                                           "runtime": {"python": "3.8"}}))
            metrics = {"success": False, "fell": False, "swing_touched": True, "hop_count": 2,
                       "additional_continuous_metric": 1.234, "contact_protocol": {"source": "live"}}
            with patch.dict(os.environ, {"DDC_BASELINE_REQUEST": str(request)}):
                result_io.capture_metrics("left_105", metrics)
                record = json.loads((root / "raw/left_105__seed0.json").read_text())
                self.assertEqual(record["metrics"], metrics)
                self.assertIs(type(record["metrics"]["fell"]), bool)
                metrics["additional_continuous_metric"] = float("nan")
                with self.assertRaisesRegex(ValueError, "Nonfinite"):
                    result_io.capture_metrics("left_105", metrics)
                self.assertEqual(json.loads((root / "raw/left_105__seed0.json").read_text()), record)

    def test_legacy_contact_reconstruction_is_disabled(self):
        spec = importlib.util.spec_from_file_location("legacy_contacts", ROOT / "benchmark/baselines/fullmetrics_post.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with self.assertRaisesRegex(RuntimeError, "live rollout"):
            module.compute(None, None, None, None, "left_105", 0.78, 50)


if __name__ == "__main__":
    unittest.main()
