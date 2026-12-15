import json
import unittest
from pathlib import Path

import numpy as np
import bressloff_positive_extension as pe


class PositiveExtensionTests(unittest.TestCase):
    def test_alignment_uses_complex_amplitudes(self):
        ref = np.array([1+0.2j, 0.8-0.1j, 0.7-0.1j])
        phase = np.exp(1j*np.array([.2, -.3, .1]))
        result = pe.align_complex(ref, ref*phase)
        self.assertLess(result["phase_residual"], 1.e-12)

    def test_report_contract_and_positive_path(self):
        report = pe.assemble([], [
            {"ratio": 1.8, "product": 1., "residual_3n": 0., "residual_5n": 0.}], [], [
            {"ratio": 1.8}],)
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report["x_rows"][-1]["ratio"], 1.8)
        self.assertEqual(report["independent_n25"][0]["ratio"], 1.8)

    def test_generated_x_path_turn_and_spectral_signs(self):
        report = json.loads((Path(__file__).parents[1] /
                             "reports/bressloff-positive-extension.json").read_bytes())
        rows = report["x_rows"]
        self.assertEqual([round(r["x"], 3) for r in rows],
                         [.035, .040, .045, .050, .055, .060, .070, .080, .090, .100])
        self.assertEqual(len(report["ratio_turn_refinements"]), 1)
        self.assertGreater(report["ratio_turn_refinements"][0]["ratio"], rows[4]["ratio"])
        self.assertGreater(rows[4]["excess"], rows[3]["excess"])
        self.assertGreater(rows[-1]["excess"], rows[-2]["excess"])
        self.assertTrue(all(r["rate"] < 0 for r in rows))
        self.assertTrue(all(r["product_magnitude"] > 0 for r in rows))

    def test_n25_brackets_refined_ratio_turn(self):
        report = json.loads((Path(__file__).parents[1] /
                             "reports/bressloff-positive-extension.json").read_bytes())
        checks = report["independent_n25"]
        self.assertEqual([c["source_kind"] for c in checks], [
            "low_endpoint", "turn_left_neighbor", "turn_refined",
            "turn_right_neighbor", "high_endpoint",
        ])
        self.assertEqual([round(c["x"], 4) for c in checks],
                         [.035, .055, .0625, .070, .100])
        self.assertTrue(all("alignment_metric" in c for c in checks))
