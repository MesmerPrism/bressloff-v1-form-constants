import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_angular_279 as m


class Angular279Tests(unittest.TestCase):
    def test_target_constants_and_input_shape(self):
        self.assertEqual(m.N, 279)
        self.assertEqual(m.M, 120)
        self.assertEqual(m.MAX_ITERATIONS, 65)
        self.assertEqual(m.SPATIAL_FACTOR, 3)
        self.assertEqual(m.HISTORY_MEMORY, 6)
        self.assertEqual(m.EXPECTED_INPUT_SHA256,
                         "67497e91750395a8a914a72879aed2fd7eb057da5d6413bdcdbbbf14636a00dd")

    def test_inversion_and_axial_interpolation(self):
        x = np.cos(2 * np.pi * np.arange(96) / 96)[None, None, :]
        y = m.axial_interpolate(x, 120)
        self.assertEqual(y.shape, (1, 1, 120))
        self.assertLess(m.inversion_error(y), 1e-14)

    def test_report_schema_includes_fine_comparison(self):
        path = Path(__file__).resolve().parents[1] / 'reports/bressloff-angular-279.json'
        report = json.loads(path.read_bytes())
        self.assertEqual(report["aperture_nodes"],m.schedule(m.Q,m.N)["nodes"])
        self.assertEqual(report["aperture_nodes"],2617)
        self.assertEqual(report["input"]["sha256"],m.EXPECTED_INPUT_SHA256)
        self.assertEqual(report["comparison"]["sha256"],m.EXPECTED_COMPARISON_SHA256)
        self.assertLess(report["five_n_check"]["fresh_map_validation"]["max"],1e-12)
        self.assertGreater(report["spatially_interpolated_m120_n243"]["relative_l2_finer_denominator"],0.)


if __name__ == "__main__":
    unittest.main()
