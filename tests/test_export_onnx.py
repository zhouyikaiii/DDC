"""An export mismatch must fail instead of allowing a successful CI result."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ddc_export_onnx", ROOT / "eval/export_onnx.py")
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


class ActionVerificationTests(unittest.TestCase):
    def test_nonfinite_outputs_fail(self):
        for field in (0, 1):
            for value in (np.nan, np.inf, -np.inf):
                pair = [np.zeros(29), np.zeros(29)]
                pair[field][3] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "Nonfinite"):
                    export.check_action_outputs(*pair)

    def test_large_error_fails(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            export.check_action_outputs(np.zeros(29), np.full(29, 0.01))

    def test_wrong_action_dimensions_fail(self):
        with self.assertRaisesRegex(ValueError, "shapes"):
            export.check_action_outputs(np.zeros(29), np.zeros(28))

    def test_finite_float32_roundoff_passes(self):
        error = export.check_action_outputs(np.zeros(29), np.full(29, 1e-6))
        self.assertAlmostEqual(error, 1e-6)


if __name__ == "__main__":
    unittest.main()
