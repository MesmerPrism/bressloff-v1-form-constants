"""Version checks using synthetic data and the aggregate report only."""
import json
from pathlib import Path
import unittest

import numpy as np


class RetinalTest(unittest.TestCase):
    def test_pixel_vote_recovers_transported_directions(self):
        from bressloff_retinal import pixel_vote
        y, x = np.indices((301, 301))
        z = (x - 150) + 1j*(150 - y)
        # A radial intensity wave has gradient along the transported zero axis.
        image = np.sin(np.abs(z)/4)
        self.assertGreater(pixel_vote(image, z/150, 0), .99)
        self.assertLess(pixel_vote(image, z/150, np.pi/4), -.99)
        with self.assertRaises(ValueError):
            pixel_vote(image*0, z/150, 0)

    def test_matching_ignores_angles_and_counts_unpaired_strokes(self):
        from bressloff_retinal import match
        a = np.array([[-1., np.pi-.001], [-1., 0.]])
        b = np.array([[-1., 0.], [-1., -np.pi+.001], [-1., .01]])
        row = match((a, np.array([0., np.pi/2])), (b, np.array([0., 0., np.pi/2])))
        self.assertEqual(row["matched_centers"], 2)
        self.assertAlmostEqual(row["max_center_distance"], .002)
        self.assertAlmostEqual(row["mean_axial_difference_deg"], 45.)
        with self.assertRaises(ValueError):
            match((a, np.zeros(2)), (b+1, np.zeros(3)))

    def test_report_distinguishes_versions_and_keeps_the_outlier(self):
        path = Path(__file__).resolve().parents[1]/"reports/bressloff-retinal.json"
        self.assertTrue(path.is_file())
        report = json.loads(path.read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report["public_claim_level"], "diagnostic")
        for name in ("author", "journal"):
            version = report["versions"][name]
            for panel in ("31b", "32b", "33b", "34b"):
                row = version["panels"][panel]
                mismatch = name == "journal" and panel == "34b"
                sign = -1 if panel == "32b" or (panel == "34b" and not mismatch) else 1
                self.assertGreater(sign*row["signed_power"], .99)
                self.assertGreater(sign*row["pixel_vote"], .4)
                self.assertAlmostEqual(row["mean_axial_error_deg"], 45 if mismatch else 0, delta=.3)
            self.assertAlmostEqual(version["pair"]["mean_axial_difference_deg"],
                                   45 if name == "author" else 0, delta=.1)
        for panel, row in report["cross_version"].items():
            self.assertGreater(row["matched_centers"], 700)
            self.assertAlmostEqual(row["mean_axial_difference_deg"],
                                   45 if panel == "34b" else 0, delta=.1)


if __name__ == "__main__":
    unittest.main()
