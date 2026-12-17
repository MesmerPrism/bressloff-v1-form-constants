import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bressloff_constrained_harmonics as analysis


class ConstrainedHarmonicsTests(unittest.TestCase):
    def test_perpendicular_spectrum_ignores_unrelated_spatial_modes(self):
        critical = analysis.unit_critical_vector(48)
        orientation = np.exp(4j * np.pi * np.arange(48) / 48)
        _, perpendicular = analysis.vector_split(orientation, critical)
        spectrum = analysis.perpendicular_spectrum(perpendicular)
        self.assertGreater(spectrum[2], 0.998)
        self.assertAlmostEqual(float(spectrum.sum()), 1.0, places=12)

    def test_full_wave_energy_includes_complex_vector_perpendicular_part(self):
        critical = analysis.unit_critical_vector(48)
        vector = critical * (0.25 + 0.0j) + np.exp(4j * np.pi * np.arange(48) / 48) * 0.5
        projection, perpendicular = analysis.vector_split(vector, critical)
        metrics = analysis.critical_wave_metrics(vector, critical, 48)
        self.assertAlmostEqual(metrics["whole_wave_energy"],
                               2.0 * np.vdot(vector, vector).real / 48)
        self.assertAlmostEqual(metrics["perpendicular_wave_energy"],
                               2.0 * np.vdot(perpendicular, perpendicular).real / 48)
        self.assertAlmostEqual(metrics["projected_wave_energy"],
                               2.0 * np.vdot(projection, projection).real / 48)

    def test_parseval_splits_critical_and_perpendicular_vectors(self):
        rng = np.random.default_rng(4)
        vector = rng.normal(size=48) + 1j * rng.normal(size=48)
        critical = analysis.unit_critical_vector(48)
        projection, perpendicular = analysis.vector_split(vector, critical)
        self.assertAlmostEqual(np.vdot(vector, vector).real,
                               np.vdot(projection, projection).real +
                               np.vdot(perpendicular, perpendicular).real,
                               places=12)
        self.assertAlmostEqual(np.vdot(critical, perpendicular), 0j, places=12)

    def test_folded_period_pi_spectrum_keeps_nyquist(self):
        field = np.zeros((3, 3, 8), dtype=float)
        field[:, :, :] = 2.0 * (-1.0) ** np.arange(8)[None, None, :]
        spectrum = analysis.angular_spectrum(field)
        self.assertAlmostEqual(spectrum[4], 1.0)
        self.assertAlmostEqual(sum(spectrum), 1.0)

    def test_cli_replay_is_deterministic_and_has_provenance(self):
        checked_in = HERE.parent / "reports" / "bressloff-constrained-harmonics.json"
        self.assertTrue(checked_in.is_file())
        report = json.loads(checked_in.read_bytes())
        self.assertEqual(report["format"], "bressloff-constrained-harmonics-v1")
        self.assertEqual(report["source_key"], "bressloff-2001")
        self.assertEqual(report["input_scope"], list(analysis.INPUTS))
        self.assertEqual(len(report["rows"]), 7)
        self.assertEqual(report["assertions"]["expected_x_fractions"], [0.75, 0.5, 0.25, 0.0])
        self.assertEqual(report["assertions"]["all_inputs_sha256"], analysis.EXPECTED_SHA256)
        self.assertEqual(report["rows"][5]["whole_wave_rms"], 0.0006997038327409266)
        self.assertEqual(report["rows"][6]["whole_wave_rms"], 0.0006997379064016834)
        self.assertGreater(report["rows"][5]["perpendicular_spectrum_folded"][2], 0.998)
        self.assertGreater(report["rows"][6]["perpendicular_spectrum_folded"][2], 0.998)
        for key in ("model_family", "source_key", "public_claim_level",
                    "rights_status", "implementation_status", "calibration",
                    "branch_claim_allowed", "stability_claim_allowed",
                    "calibration_claim_allowed", "perpendicular_comparisons"):
            self.assertIn(key, report)
        self.assertFalse(report["branch_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertFalse(report["calibration_claim_allowed"])

        root_text = os.environ.get("FIGURE38_ROOT")
        if not root_text:
            return
        root = Path(root_text)
        self.assertTrue(root.is_dir())
        with tempfile.TemporaryDirectory() as temp:
            first = Path(temp) / "first.json"
            second = Path(temp) / "second.json"
            analysis.run(root, first)
            analysis.run(root, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            replay = json.loads(first.read_bytes())
            self.assertEqual(replay["input_scope"], list(analysis.INPUTS))
            self.assertEqual(replay["assertions"]["all_inputs_sha256"], analysis.EXPECTED_SHA256)
            self.assertEqual(len(replay["rows"]), 7)
            report = replay
            for key in ("model_family", "source_key", "public_claim_level",
                        "rights_status", "implementation_status", "calibration"):
                self.assertIn(key, report)
            self.assertFalse(report["branch_flag"])
            self.assertFalse(report["stability_flag"])
            self.assertFalse(report["branch_claim_allowed"])
            self.assertFalse(report["stability_claim_allowed"])
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertEqual(report["assertions"]["expected_x_fractions"],
                             [0.75, 0.5, 0.25, 0.0])


if __name__ == "__main__":
    unittest.main()
