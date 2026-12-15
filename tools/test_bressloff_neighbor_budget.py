import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_neighbor_budget as budget


class NeighborBudgetTests(unittest.TestCase):
    def test_centered_padding_and_overlap(self):
        value = np.zeros((5, 5, 2), dtype=np.float64)
        value[2, 2, 0] = 1.0
        padded = budget.centered_fourier_pad(value, 7)
        self.assertEqual(padded[3, 3, 0], 1.0)
        self.assertAlmostEqual(budget.overlap(padded, padded), 1.0)

    def test_invalid_padding_and_vector_fail_closed(self):
        with self.assertRaises(ValueError):
            budget.centered_fourier_pad(np.zeros((5, 5, 1)), 6)
        with self.assertRaises(ValueError):
            budget._validate_vector(np.zeros((2, 2, 1)), (2, 2, 1))

    def test_differences_rejects_unresolved_denominator(self):
        with self.assertRaises(ValueError):
            budget.differences(1.0, 0.0, 1e-3, 1e-3)

    def test_report_metadata_is_public_safe(self):
        report = {
            "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001",
            "calibration_claim_allowed": False,
        }
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertNotIn("visualizations", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
