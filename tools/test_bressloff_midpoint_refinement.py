import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("subject", HERE / "bressloff_midpoint_refinement.py")
subject = importlib.util.module_from_spec(spec)
spec.loader.exec_module(subject)


class RefinementTests(unittest.TestCase):
    def test_metadata_has_two_independent_cases_and_false_flags(self):
        self.assertEqual([x["id"] for x in subject.CASES], ["angular", "spatial"])
        self.assertFalse(subject.CASES[0]["n"] == subject.CASES[0]["m"])
        self.assertEqual(set(subject.STANDARD_METADATA), {"model_family", "source_key",
                                                         "implementation_status", "public_claim_level",
                                                         "rights_status"})
        self.assertEqual(subject.CLAIM_FLAGS, {"calibration_claim_allowed": False,
                                               "stability_claim_allowed": False})

    def test_resample_transfer_preserves_constant(self):
        plane = np.ones((45, 45, 72))
        transferred = subject.transfer_seed(plane, 63, 72)
        self.assertTrue(np.allclose(transferred, 1.0, atol=1e-12))

    def test_relative_metric_uses_finer_denominator(self):
        reference = np.zeros((9, 9, 2))
        target = np.zeros_like(reference)
        target[1, 0, 0] = 1.0
        translation, aligned = subject.direct_translation(reference, target)
        self.assertTrue(np.isfinite(translation["dx"]))
        self.assertEqual(aligned.shape, target.shape)
        self.assertAlmostEqual(subject.relative_correction_l2(target, target, translation), 0.0, places=12)

    def test_pause_is_hard_stop(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "PAUSE"
            marker.touch()
            with self.assertRaises(RuntimeError):
                subject.check_pause([marker])

    def test_acceptance_rejects_missing_gauge_and_checks_all_residuals(self):
        field = np.zeros((3, 3, 2))
        metric = {f"{kind}_{factor}n": 0.0
                  for factor in (3, 5, 7)
                  for kind in ("residual", "independent_residual")}
        metric["translation"] = {"success": True}
        result = {"translation_gauge_residual": None}
        checks = subject.acceptance_checks(result, field, metric)
        self.assertFalse(checks["accepted"])
        result["translation_gauge_residual"] = 1.0e-14
        self.assertTrue(subject.acceptance_checks(result, field, metric)["accepted"])


if __name__ == "__main__":
    unittest.main()
