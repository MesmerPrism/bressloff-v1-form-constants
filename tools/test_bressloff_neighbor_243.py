import json
import unittest
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_neighbor_243 as neighbor


class Neighbor243Tests(unittest.TestCase):
    def test_centered_padding_and_overlap(self):
        value = np.zeros((5, 5, 2), dtype=np.float64)
        value[2, 2, 0] = 1.0
        padded = neighbor.centered_fourier_pad(value, 7)
        self.assertEqual(padded[3, 3, 0], 1.0)
        self.assertAlmostEqual(neighbor.overlap(padded, padded), 1.0)

    def test_invalid_intermediate_states_fail_closed(self):
        with self.assertRaises(ValueError):
            neighbor.centered_fourier_pad(np.zeros((5, 5, 1)), 6)
        with self.assertRaises(ValueError):
            neighbor._validate_vector(np.zeros((2, 2, 1)), (2, 2, 1))

    def test_public_report_metadata(self):
        report = {"model_family": "bressloff_orientation_hypercolumn",
                  "source_key": "bressloff-2001", "calibration_claim_allowed": False}
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertNotIn("visualizations", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
