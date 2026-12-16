import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bressloff_hexagon_junction as study


def report_values(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from report_values(item)
    elif isinstance(value, list):
        for item in value:
            yield from report_values(item)
    else:
        yield value


class HexagonJunctionTests(unittest.TestCase):
    def test_report_contract_and_relative_cli(self):
        report = study.make_report(
            {}, [], [],
            "python tools/bressloff_hexagon_junction.py --out reports/bressloff-hexagon-junction.json",
        )
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertFalse(report["stability_claim_allowed"])
        self.assertTrue(all(not Path(str(v)).is_absolute() for v in report["fields"].values()))
        self.assertTrue(report["reproducible_cli"].startswith("python tools/"))

    def test_physical_inversion_uses_odd_grid_roll(self):
        x = np.arange(25.0).reshape(5, 5)
        expected = study.b.even(x)
        np.testing.assert_allclose(study.inversion_even(x), expected)
        np.testing.assert_allclose(
            study.centered_inversion_even(x), 0.5 * (x + x[::-1, ::-1])
        )

    def test_weighted_projection_is_finite(self):
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.normal(size=(12, 2)))
        weight = np.linspace(1.0, 2.0, 12)
        coeff, weighted, delta = study.project_pair(rng.normal(size=12), q, weight)
        self.assertEqual(coeff.shape, (2,))
        self.assertEqual(weighted.shape, (2,))
        self.assertTrue(np.isfinite(delta).all())

    def test_generated_report_has_independent_residuals_and_tangent_pairs(self):
        report = json.loads(
            (ROOT / "reports" / "bressloff-hexagon-junction.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual({row["n"] for row in report["cases"]}, {19, 25})
        self.assertEqual(len(report["branches"]), 8)
        self.assertTrue(all(row["stationary"]["product"] > 0 for row in report["branches"]))
        self.assertTrue(all(row["stationary"]["residual_5n"] < 1e-10 for row in report["branches"]))
        self.assertTrue(all(len(row["tangent_pairs"]) == 2 for row in report["cases"]))
        self.assertTrue(all(mode["difference_share"] is not None
                            for case in report["cases"]
                            for mode in case["shape_modes"]))
        self.assertTrue(all(not Path(str(value)).is_absolute()
                            for value in report_values(report)))


if __name__ == "__main__":
    unittest.main()
