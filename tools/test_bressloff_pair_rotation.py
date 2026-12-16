import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_pair_rotation as study


class PairRotationTests(unittest.TestCase):
    def test_target_gains_are_exact_midpoint_excesses(self):
        gains = study.target_gains(0.16593051289743665, (0.0007, 0.0014, 0.0028))
        self.assertTrue(np.allclose(gains, [0.16663051289743665, 0.16733051289743665, 0.16873051289743666], rtol=0, atol=1e-16))

    def test_principal_angles_report_two_dimensional_span(self):
        left = np.eye(3)[:2]
        right = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
        result = study.subspace_principal_angles(left, right)
        self.assertEqual(result["dimension"], 2)
        self.assertTrue(np.allclose(result["cosines"], [1.0, 0.6]))
        self.assertTrue(np.allclose(result["angles_radians"], [0.0, np.arccos(0.6)]))

    def test_zero_rate_interpretation_requires_rate_evidence(self):
        self.assertEqual(study.zero_rate_interpretation([-0.001, -0.0008], [0.1, 0.2]), "no_zero_rate_evidence")
        self.assertEqual(study.zero_rate_interpretation([-1e-10, 2e-10], [0.1, 0.2]), "sampled_near_zero_rate")

    def test_report_schema_is_public_safe(self):
        path = Path(__file__).resolve().parents[1] / "reports" / "bressloff-pair-rotation.json"
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(report["calibration_claim_allowed"])
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"(?i)[a-z]:[\\/](?:Users|Work)[\\/]")


if __name__ == "__main__":
    unittest.main()
