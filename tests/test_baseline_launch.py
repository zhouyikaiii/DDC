"""Guard costly launch mistakes without starting any training process."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import train_baseline as launch
import check_training_data as check

try:
    import numpy as np
except ImportError:
    np = None


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ddc baseline test ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "training/holosoma_baseline"
        self.source.mkdir(parents=True)
        shutil.copy2(launch.HANDOFF, self.source / "baseline_handoff.json")
        self.args = launch.parser().parse_args(["--data", str(self.root / "train clips"), "--torchrun", sys.executable])

    def verification_mock(self, source_error=None):
        verify = mock.Mock(return_value={"status": "pass"}, side_effect=source_error)
        return mock.patch.dict(sys.modules, {"verify_training_source": types.SimpleNamespace(verify_source=verify)})

    def test_dry_run_never_executes_or_sets_eula(self):
        with mock.patch.object(launch, "make_plan", return_value={"mode": "dry_run"}), \
             mock.patch.object(launch, "execute_plan") as execute, \
             mock.patch.object(launch.subprocess, "run") as run, \
             mock.patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch.main([]), 0)
            execute.assert_not_called()
            run.assert_not_called()
            self.assertNotIn("OMNI_KIT_ACCEPT_EULA", os.environ)

    def test_handoff_overrides_inherited_wrong_run(self):
        poisoned = {"DATA": "/wrong/test", "CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
                    "NUM_ENVS": "16384", "BUFFER": "999", "ITERS": "2", "SEED": "99",
                    "CKPT": "/wrong/model.pt", "WORLD_SIZE": "8", "RANK": "7", "PYTHONPATH": "/old/fork"}
        plan = launch.make_plan(self.args, self.root)
        with mock.patch.dict(os.environ, poisoned), self.verification_mock(), \
             mock.patch.object(launch, "validate_training_data", return_value={"status": "pass"}), \
             mock.patch.object(launch.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch.execute_plan(plan, self.root), 0)
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0,1")
        self.assertEqual(env["NUM_ENVS"], "8192")
        self.assertEqual(env["BUFFER"], "384")
        self.assertEqual(env["ITERS"], "400000")
        self.assertEqual(env["SEED"], "42")
        self.assertEqual(env["CKPT"], "")
        self.assertEqual(env["DATA"], str((self.root / "train clips").resolve()))
        self.assertEqual(env["PYTHONPATH"], str(self.source / "src/holosoma"))
        self.assertNotIn("WORLD_SIZE", env)
        self.assertNotIn("RANK", env)
        self.assertEqual(run.call_args.args[0], ["bash", str(self.source / "train_full.sh")])
        self.assertEqual(run.call_args.kwargs["cwd"], str(self.source))

    def test_gpu_count_and_duplicates_are_rejected(self):
        for gpu_string in ("0", "0,1,2", "0,0", "00,0", "", "0,", "0;false,1"):
            with self.subTest(gpus=gpu_string):
                self.args.gpus = gpu_string
                with self.assertRaises(ValueError):
                    launch.make_plan(self.args, self.root)

    def test_caller_python_and_wandb_resume_are_removed_but_auth_is_kept(self):
        poisoned = {
            "PYTHON_EXEC": "/wrong/python", "WANDB_RUN_ID": "previous-run",
            "WANDB_RESUME": "must", "WANDB_API_KEY": "unit-test-placeholder",
            "WANDB_ENTITY": "test-team",
        }
        plan = launch.make_plan(self.args, self.root)
        with mock.patch.dict(os.environ, poisoned), self.verification_mock(), \
             mock.patch.object(launch, "validate_training_data", return_value={"status": "pass"}), \
             mock.patch.object(launch.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launch.execute_plan(plan, self.root), 0)
        env = run.call_args.kwargs["env"]
        for key in ("PYTHON_EXEC", "WANDB_RUN_ID", "WANDB_RESUME"):
            self.assertNotIn(key, env)
            self.assertIn(key, plan["environment_unset"])
        self.assertEqual(env["WANDB_API_KEY"], poisoned["WANDB_API_KEY"])
        self.assertEqual(env["WANDB_ENTITY"], poisoned["WANDB_ENTITY"])
        self.assertNotIn(poisoned["WANDB_API_KEY"], plan["shell_command"])

    def test_shell_preview_has_the_same_environment_cleanup_as_execution(self):
        poisoned = {key: "inherited-value" for key in launch.UNSET_ENV_KEYS}
        poisoned.update(NUM_ENVS="16384", CKPT="/old/checkpoint.pt", WANDB_API_KEY="unit-test-placeholder")
        plan = launch.make_plan(self.args, self.root)
        tokens = shlex.split(plan["shell_command"])
        self.assertEqual(tokens.pop(0), "env")
        unset = []
        while tokens and tokens[0] == "-u":
            tokens.pop(0)
            unset.append(tokens.pop(0))
        self.assertEqual(unset, plan["environment_unset"])
        self.assertEqual(unset, list(launch.UNSET_ENV_KEYS))
        assignments = {}
        while tokens and "=" in tokens[0]:
            key, value = tokens.pop(0).split("=", 1)
            assignments[key] = value
        self.assertEqual(assignments, plan["environment_overrides"])
        self.assertEqual(tokens, plan["command"])
        with mock.patch.dict(os.environ, poisoned), self.verification_mock(), \
             mock.patch.object(launch, "validate_training_data", return_value={"status": "pass"}), \
             mock.patch.object(launch.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            shell_environment = os.environ.copy()
            for key in unset:
                shell_environment.pop(key, None)
            shell_environment.update(assignments)
            launch.execute_plan(plan, self.root)
        self.assertEqual(run.call_args.kwargs["env"], shell_environment)

    def test_additional_seeds_have_distinct_run_names(self):
        for seed in (43, 44):
            self.args.seed = seed
            plan = launch.make_plan(self.args, self.root)
            self.assertEqual(plan["environment_overrides"]["RUN_NAME"], f"polygon_w20_seed{seed}")
            self.args.run_name = "polygon_w20"
            with self.assertRaises(ValueError):
                launch.make_plan(self.args, self.root)
            self.args.run_name = None

    def test_source_corruption_blocks_launch_before_data_read(self):
        plan = launch.make_plan(self.args, self.root)
        with self.verification_mock(ValueError("source mismatch")), \
             mock.patch.object(launch, "validate_training_data") as data, \
             mock.patch.object(launch.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "source mismatch"):
                launch.execute_plan(plan, self.root)
            data.assert_not_called()
            run.assert_not_called()

    def test_wrong_training_data_blocks_launch(self):
        plan = launch.make_plan(self.args, self.root)
        with self.verification_mock(), \
             mock.patch.object(launch, "validate_training_data", side_effect=ValueError("wrong train720")), \
             mock.patch.object(launch.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "wrong train720"):
                launch.execute_plan(plan, self.root)
            run.assert_not_called()

    def test_missing_torchrun_is_not_executed(self):
        self.args.torchrun = str(self.root / "missing torchrun")
        plan = launch.make_plan(self.args, self.root)
        with mock.patch.object(launch.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "torchrun"):
                launch.execute_plan(plan, self.root)
            run.assert_not_called()

    def test_relative_torchrun_is_resolved_before_launcher_changes_directory(self):
        self.args.torchrun = "env/bin/torchrun"
        with mock.patch.object(launch.shutil, "which", return_value="env/bin/torchrun"):
            plan = launch.make_plan(self.args, self.root)
        self.assertEqual(plan["environment_overrides"]["TORCHRUN"], str(Path("env/bin/torchrun").absolute()))


class DatasetManifestTests(unittest.TestCase):
    def test_manifest_is_sorted_lf_and_filename_sensitive(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            a, b = directory / "a.npz", directory / "b.npz"
            a.write_bytes(b"a"); b.write_bytes(b"b")
            expected = hashlib.sha256((hashlib.sha256(b"a").hexdigest() + "  a.npz\n" +
                                       hashlib.sha256(b"b").hexdigest() + "  b.npz\n").encode()).hexdigest()
            actual, _ = check.dataset_manifest([b, a])
            self.assertEqual(actual, expected)
            b.rename(directory / "renamed.npz")
            renamed, _ = check.dataset_manifest(list(directory.glob("*.npz")))
            self.assertNotEqual(renamed, expected)

    def test_wrong_count_and_content_refuse_data(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp); data = directory / "train"; data.mkdir()
            handoff = directory / "handoff.json"
            handoff.write_text(json.dumps({"dataset": {"npz_file_count": 1, "manifest_sha256": "0" * 64}}))
            with self.assertRaisesRegex(ValueError, "Expected original train"):
                check.validate_training_data(data, handoff)
            (data / "clip.npz").write_bytes(b"wrong content")
            with self.assertRaisesRegex(ValueError, "does not match"):
                check.validate_training_data(data, handoff)


@unittest.skipIf(np is None, "NumPy is required for NPZ schema tests")
class DatasetSchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "train"; self.data.mkdir()
        self.handoff = self.root / "baseline_handoff.json"
        self.robot = self.root / "robot.json"
        self.robot.write_text(json.dumps({"dof_names": ["a", "b"], "num_dofs": 2, "control_hz": 50}))
        command = self.root / "src/holosoma/holosoma/config_values/wbt/g1/command.py"
        command.parent.mkdir(parents=True)
        command.write_text("motion_config=MotionConfig(body_names_to_track=['pelvis'],body_name_ref=['pelvis'])\n")
        self.arrays = dict(fps=np.array([50.0]), joint_names=np.array(["a", "b"]),
                           body_names=np.array(["pelvis"]), joint_pos=np.zeros((3, 9)),
                           joint_vel=np.zeros((3, 8)), body_pos_w=np.zeros((3, 1, 3)),
                           body_quat_w=np.zeros((3, 1, 4)), body_lin_vel_w=np.zeros((3, 1, 3)),
                           body_ang_vel_w=np.zeros((3, 1, 3)), reference_support_phase=np.ones((3, 2)),
                           reference_support_state=np.zeros(3, dtype=np.int64))
        self.arrays["joint_pos"][:, 3] = 1.0
        self.arrays["body_quat_w"][:, :, 0] = 1.0

    def validate(self):
        path = self.data / "clip.npz"
        np.savez(path, **self.arrays)
        digest, _ = check.dataset_manifest([path])
        self.handoff.write_text(json.dumps({"dataset": {"npz_file_count": 1, "manifest_sha256": digest}}))
        return check.validate_training_data(self.data, self.handoff, self.robot, self.root)

    def test_valid_schema_without_training_imports(self):
        self.assertEqual(self.validate()["status"], "pass")
        self.assertNotIn("isaacsim", sys.modules)

    def test_nonfinite_numeric_field_is_rejected_even_if_hash_matches(self):
        self.arrays["body_lin_vel_w"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.validate()

    def test_rootless_or_wrong_phase_shape_is_rejected(self):
        self.arrays["joint_pos"] = np.ones((3, 2))
        with self.assertRaisesRegex(ValueError, "joint_pos"):
            self.validate()

    def test_missing_support_phase_does_not_silently_fallback(self):
        del self.arrays["reference_support_phase"]
        with self.assertRaisesRegex(ValueError, "missing keys"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
