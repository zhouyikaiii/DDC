"""Outcome identity, split leakage, contact protocol, and selection safeguards."""
import copy
from concurrent.futures import Future
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "tools"))
import protocol_io as io
import runner
import select_checkpoint as selection


def example_record(protocol="ablation-v1"):
    schema = io.read_json(ROOT / "eval/metric_schema.json")
    defaults = {"str": "", "int": 0, "float": 0.0, "bool": False, "list": []}
    metrics = {name: copy.deepcopy(defaults[kind]) for name, kind in schema.items()}
    metrics.update(motion_id="left_1", seed=0, support_foot="L", T=3, single_window=[0, 3],
                   success_sustained=True, success=True)
    if protocol == "benchmark-v1":
        metrics.update(contact_protocol={
            "version": "foot_world_plane_normal_force_v1",
            "sample_phase": "post_policy_inference_pre_actuation_live_mjdata_after_mj_forward",
            "integration_state_preservation": "mjSTATE_INTEGRATION_saved_and_restored_around_metric_mj_forward",
            "excluded_contacts": ["foot-foot", "foot-shin", "foot-other_non_ground"],
        }, contact_trace_sha256="1" * 64)
    identity = {key: "0" * 64 for key in ("checkpoint_sha256", "code_sha256", "data_sha256", "manifest_sha256")}
    identity.update(method="ddc", protocol=protocol, split="test", condition="clean",
                    motion_id="left_1", **{"class": "P0S0"}, evaluation_seed=0)
    return dict(schema_version=1, identity=identity, metrics=metrics)


class RawValidationTests(unittest.TestCase):
    def test_worker_failure_cancels_pending_rollouts(self):
        failed, pending = Future(), Future()
        failed.set_exception(ValueError("rollout failed"))
        with self.assertRaisesRegex(ValueError, "rollout failed"):
            runner.collect_worker_results([failed, pending])
        self.assertTrue(pending.cancelled())

    def test_complete_raw_and_exact_resume_identity(self):
        record = example_record()
        io.validate_raw(record, copy.deepcopy(record["identity"]))
        different = dict(record["identity"], code_sha256="f" * 64)
        with self.assertRaisesRegex(ValueError, "identity differs"):
            io.validate_raw(record, different)

    def test_boolean_rate_is_not_an_individual_outcome(self):
        record = example_record()
        record["metrics"]["success"] = 1.0
        with self.assertRaisesRegex(ValueError, "type"):
            io.validate_raw(record)

    def test_missing_or_nonfinite_metrics_are_rejected(self):
        for mutation in ("missing", "nan", "nested_nan"):
            record = example_record()
            if mutation == "missing":
                del record["metrics"]["track_Evel"]
            elif mutation == "nan":
                record["metrics"]["xcom_margin_ml_min"] = float("nan")
            else:
                record["metrics"]["extra"] = {"bad": float("inf")}
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                io.validate_raw(record)

    def test_benchmark_cannot_relabel_legacy_contact_metrics(self):
        record = example_record()
        record["identity"]["protocol"] = "benchmark-v1"
        with self.assertRaisesRegex(ValueError, "contact"):
            io.validate_raw(record)
        io.validate_raw(example_record("benchmark-v1"))
        for key in ("version", "sample_phase", "integration_state_preservation", "excluded_contacts"):
            changed = example_record("benchmark-v1")
            changed["metrics"]["contact_protocol"].pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                io.validate_raw(changed)

    def test_both_is_pooled_per_rollout_not_simultaneous(self):
        record = example_record()
        record["metrics"].update(hop_count=1, swing_touched=True, success=False, success_sustained=False)
        io.validate_raw(record)
        categories = io.classify(record["metrics"])
        self.assertTrue(categories["Marginal"])
        self.assertTrue(categories["both"])
        self.assertFalse(categories["touchdown_only"])
        self.assertFalse(categories["hop_only"])

    def test_duplicate_motion_seed_is_rejected(self):
        record = example_record()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            io.summarize([record, copy.deepcopy(record)])

    def test_resume_checks_trace_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = example_record()
            record["identity"]["save_trace"] = True
            trace = root / "trace.npz"; trace.write_bytes(b"trace")
            record["trace"] = dict(path=trace.name, size=5, sha256=io.sha256_file(trace))
            path = root / "raw.json"; io.atomic_json(path, record)
            self.assertEqual(runner.read_existing(path, record["identity"], root), record)
            trace.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "changed trace"):
                runner.read_existing(path, record["identity"], root)


class ManifestTests(unittest.TestCase):
    def test_published_split_and_checksums_are_pinned(self):
        metadata = ROOT / "data/data_stratified_900"
        rows, digests = runner.verified_split_inputs(metadata / "manifest.csv", metadata / "SHA256SUMS", "val")
        self.assertEqual(len(rows), 90)
        self.assertEqual(len(digests), 900)
        with tempfile.TemporaryDirectory() as directory:
            changed = Path(directory) / "manifest.csv"
            original = (metadata / "manifest.csv").read_text()
            changed.write_text(original.replace(",val", ",TEMP").replace(",test", ",val").replace(",TEMP", ",test"))
            self.assertEqual(len(io.load_split_manifest(changed, "val")), 90)
            with self.assertRaisesRegex(ValueError, "released.*split"):
                runner.verified_split_inputs(changed, metadata / "SHA256SUMS", "val")
            sums = Path(directory) / "SHA256SUMS"
            sums.write_text((metadata / "SHA256SUMS").read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "checksum list"):
                runner.verified_split_inputs(metadata / "manifest.csv", sums, "val")

    def test_selection_dry_run_checks_split_before_checkpoints(self):
        args = SimpleNamespace(protocol="ablation-v1", manifest=Path("invalid.csv"), checksums=Path("invalid.sums"), dry_run=True)
        with mock.patch.object(selection, "verified_split_inputs", side_effect=ValueError("wrong split")), \
             mock.patch.object(selection, "checkpoint_inventory") as inventory:
            with self.assertRaisesRegex(ValueError, "wrong split"):
                selection.run_selection(args)
            inventory.assert_not_called()

    def write_manifest(self, directory, rows):
        path = Path(directory) / "manifest.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["motion", "class", "split", "pelvis", "swing"])
            writer.writeheader(); writer.writerows(rows)
        return path

    def rows(self):
        return [dict(motion=f"left_{10 * c + n}", **{"class": f"P{c // 3}S{c % 3}"},
                     split="test", pelvis="0.000", swing="0.000") for c in range(9) for n in range(10)]

    def test_classes_come_from_manifest_not_rounded_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            result = io.load_split_manifest(self.write_manifest(directory, self.rows()), "test")
            self.assertEqual(len(result), 90)
            self.assertEqual(len({row["class"] for row in result}), 9)

    def test_wrong_class_balance_and_cross_split_leakage_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = self.rows(); rows[0]["class"] = "P2S2"
            with self.assertRaisesRegex(ValueError, "nine classes"):
                io.load_split_manifest(self.write_manifest(directory, rows), "test")
            rows = self.rows(); rows.append(dict(rows[0], split="val"))
            with self.assertRaisesRegex(ValueError, "Repeated"):
                io.load_split_manifest(self.write_manifest(directory, rows), "test")


class CheckpointSelectionTests(unittest.TestCase):
    def test_candidates_compare_known_training_identity_without_guessing(self):
        known = {}
        selection.check_training_identity({"training_seed": None, "run_id": None}, known)
        self.assertEqual(known, {})
        selection.check_training_identity({"training_seed": 43, "run_id": "run-a", "embedded_config_sha256": "a" * 64}, known)
        selection.check_training_identity({"training_seed": None, "run_id": "run-a"}, known)
        for key, value in (("training_seed", 44), ("run_id", "run-b"), ("embedded_config_sha256", "b" * 64)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                selection.check_training_identity({key: value}, dict(known))

    def test_mixed_training_runs_fail_before_scoring(self):
        _, coarse = selection.candidate_steps("polygon_w20")
        inventory = {step: Path(f"model_{step:07d}.pt") for step in coarse}
        def metadata(path):
            step = int(path.stem.split("_")[1])
            return dict(training_seed=43, run_id="run-a" if step == coarse[0] else "run-b",
                        embedded_config_sha256="a" * 64, step=step, actor_observation_dimension=463)
        args = SimpleNamespace(protocol="ablation-v1", manifest=Path("manifest.csv"), checksums=Path("SHA256SUMS"),
                               checkpoint_dir=Path("checkpoints"), variant="polygon_w20", dry_run=False)
        with mock.patch.object(selection, "verified_split_inputs"), \
             mock.patch.object(selection, "checkpoint_inventory", return_value=inventory), \
             mock.patch.object(selection, "checkpoint_information", side_effect=metadata), \
             mock.patch.object(selection, "sha256_file", return_value="c" * 64), \
             mock.patch.object(selection, "evaluate_checkpoint") as evaluate:
            with self.assertRaisesRegex(ValueError, "run_id differs"):
                selection.run_selection(args)
            evaluate.assert_not_called()

    def test_candidate_embedded_step_and_actor_dimensions_are_checked_before_scoring(self):
        for update, message in (({"step": 194000}, "embedded step"), ({"actor_observation_dimension": 163}, "observation dimension")):
            metadata = dict(training_seed=None, run_id=None, embedded_config_sha256=None, step=190000, actor_observation_dimension=463)
            metadata.update(update)
            with self.subTest(update=update), mock.patch.object(selection, "checkpoint_information", return_value=metadata):
                with self.assertRaisesRegex(ValueError, message):
                    selection.candidate_metadata({190000: Path("model_0190000.pt")}, "polygon_w20")

    def score(self, step, k, phase):
        return dict(step=step, K=k, N=90 * k, success_count=123, checkpoint_sha256="a" * 64)

    def test_original_grids_and_tie_break_are_preserved(self):
        for variant in selection.VARIANTS:
            low, steps = selection.candidate_steps(variant)
            self.assertEqual(low, 190000 if variant in ("polygon_w20", "polygon_w20_no_mos") else 180000)
            self.assertEqual(steps, sorted(set(range(low, 400001, 4000)) | {400000}))
        calls = []
        def score(step, k, phase):
            calls.append((step, k, phase)); return self.score(step, k, phase)
        result = selection.selection_schedule("polygon_w20", score, lambda steps, phase: None)
        self.assertEqual(result["selected_step"], 190000)
        self.assertEqual(len([call for call in calls if call[1] == 10]), 10)
        self.assertEqual({call[0] for call in calls if call[1] == 10}, set(result["finalists"]))
        self.assertEqual(result["selection_split"], "val")
        self.assertFalse(result["test_used_for_selection"])
        self.assertTrue(all(190000 <= step <= 400000 for step in result["fine_steps"]))

    def test_missing_coarse_does_not_run_any_scoring(self):
        score = mock.Mock()
        with self.assertRaisesRegex(ValueError, "Missing coarse"):
            selection.selection_schedule("polygon_w20", score,
                                         lambda steps, phase: selection.require_candidates({}, steps, phase))
        score.assert_not_called()

    def test_missing_fine_is_not_silently_skipped(self):
        _, coarse = selection.candidate_steps("polygon_w20")
        inventory = {step: Path(f"model_{step:07d}.pt") for step in coarse}
        calls = []
        def score(step, k, phase):
            calls.append((step, k, phase)); return self.score(step, k, phase)
        with self.assertRaisesRegex(ValueError, "Missing fine"):
            selection.selection_schedule("polygon_w20", score,
                                         lambda steps, phase: selection.require_candidates(inventory, steps, phase))
        self.assertTrue(all(k == 3 and phase == "coarse" for _, k, phase in calls))

    def test_duplicate_step_filenames_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ("model_0190000.pt", "model_190000.pt"):
                (Path(directory) / name).write_bytes(b"placeholder")
            with self.assertRaisesRegex(ValueError, "Two checkpoint"):
                selection.checkpoint_inventory(Path(directory))


if __name__ == "__main__":
    unittest.main()
