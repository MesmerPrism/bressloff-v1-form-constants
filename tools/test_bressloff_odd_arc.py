import json
import unittest
from pathlib import Path

import numpy as np

import bressloff_odd_arc as arc


class OddArcTests(unittest.TestCase):
    def test_prolongate_preserves_constant_mode(self):
        u = np.ones((5, 5, 2))
        self.assertTrue(np.allclose(arc.prolongate(u, 9), 1.0))

    def test_unwraps_phase(self):
        rows = [{"invariant_product_phase": x} for x in (3.0, -3.1, -2.9)]
        arc.add_phase(rows)
        self.assertGreater(rows[-1]["invariant_product_phase_unwrapped"], 3.0)

    def test_generated_report_contract(self):
        report = json.loads((Path(__file__).parents[1] / "reports/bressloff-odd-arc.json").read_bytes())
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertGreaterEqual(len(report["rows"]), 2)
        converged = [r for r in report["rows"] if r["status"] == "converged"]
        self.assertTrue(converged)
        self.assertAlmostEqual(converged[-1]["normalized_alpha"], 12.0)
        self.assertTrue(all(a["gain"] < b["gain"] for a, b in zip(converged, converged[1:])))
        self.assertTrue(all(r["residual_p5n"] < 1.e-10 for r in converged))
        self.assertTrue(all(np.isfinite(r["invariant_product_phase_unwrapped"]) for r in converged))
        self.assertEqual([r["n"] for r in report["independent_grids"]], [25, 31])
        self.assertTrue(all(r["status"] == "converged" and r["residual_p5n"] < 1.e-10
                            for r in report["independent_grids"]))
