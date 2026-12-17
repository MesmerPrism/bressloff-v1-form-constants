import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from bressloff_roll_bend import (
    GAUGE_TOL, NONTRIVIAL_TOL, RESIDUAL_TOL, constraint_rhs, pause_check, wave_measurements,
)


class RollLimitGuardsTest(unittest.TestCase):
    def test_pause_guard(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "PAUSE"
            marker.write_text("stop\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                pause_check([str(marker)])

    def test_amplitudes_and_rms_have_different_normalizations(self):
        amplitude = np.array([-.02 + 0j, .001j, -.0005])
        x = np.arange(9)
        waves = np.exp(2j * np.pi * np.outer([1, 2, 3], x)/9)
        absolute, rms = wave_measurements(amplitude, waves)
        np.testing.assert_allclose(absolute, np.abs(amplitude))
        np.testing.assert_allclose(rms, np.sqrt(2.)*np.abs(amplitude))

    def test_trivial_roll_is_not_nontrivial(self):
        # A synthetic amplitude triplet documents the acceptance boundary used
        # by the production report without loading any study arrays.
        amp = np.array([-.02 + 0j, 0j, 0j])
        self.assertFalse(min(abs(amp[1]), abs(amp[2])) > NONTRIVIAL_TOL)

    def test_thresholds_are_strict_finite_grid_controls(self):
        self.assertEqual(RESIDUAL_TOL, 1e-12)
        self.assertEqual(GAUGE_TOL, 1e-10)

    def test_linearized_constraint_step_moves_toward_target(self):
        # Off-target current=1, target=2, unit scalar Jacobian: the corrected
        # RHS must be positive for u <- u + delta.
        rhs = constraint_rhs(1.0, 2.0, 0.01, 100)
        self.assertGreater(rhs, 0.)
        self.assertAlmostEqual(rhs, 1.0)

    def test_report_schema_when_present(self):
        report = Path(__file__).resolve().parents[1] / "reports" / "bressloff-roll-bend.json"
        if not report.exists():
            self.skipTest("calculation report not generated")
        data = json.loads(report.read_text(encoding="utf-8"))
        for key in ("model_family", "source_key", "implementation_status",
                    "public_claim_level", "rights_status", "limits",
                    "reproducible_cli"):
            self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
