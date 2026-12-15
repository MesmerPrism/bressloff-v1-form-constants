import unittest

import bressloff_aperture_runs as study
import numpy as np


class ApertureRunTests(unittest.TestCase):
    def test_native_60_and_line(self):
        for width, kind in [(60, "even"), (0, "odd")]:
            cfg = study.cell(9, 1.03)
            actual = study.operator(cfg, width)
            native = study.e.build(dict(cfg, kind=kind))
            for x, y in zip(actual, native):
                np.testing.assert_allclose(x, y, atol=1e-14, rtol=0.)

    def test_full_aperture(self):
        cfg = study.cell(9, 1.)
        w, d = study.operator(cfg, 90)
        self.assertAlmostEqual(float(np.ptp(d, axis=2).max()), 0.)
        np.testing.assert_allclose(d[1, 0], study.a.lateral("even", study.M, 1., 90), atol=1e-13)
        self.assertEqual(study.peak(90)["parity"], "both")

    def test_paired_input(self):
        start = study.initial(9)
        np.testing.assert_allclose(study.initial(13)[:, :1, :1], start[:, :1, :1], atol=1.e-14)
        np.testing.assert_allclose(study.interpolate(study.initial(13), 17),
                                   study.initial(17), atol=1.e-14, rtol=0.)
        self.assertTrue(np.all(abs(start.mean(axis=(1, 2, 3))) < 1.e-15))
        self.assertFalse(np.allclose(start[0], start[1]))

    def test_grid_metric_uses_finer_norm(self):
        def mode(n):
            x = np.arange(n)*2*np.pi/n
            return np.cos(6*x[:, None] - 5*x[None, :])[None, :, :, None]

        diff = study.relative(study.interpolate(mode(13), 17), 2*mode(17))
        np.testing.assert_allclose(diff, [.5], rtol=0., atol=1.e-14)

    def test_rotated_modes(self):
        for width in study.a.ANGLES:
            row = dict(q=1.05, degrees=width)
            cfg = study.cell(9, row["q"])
            w, d = study.operator(cfg, width)
            for parity, vectors in zip(study.PARITIES, study.basis(row)):
                gain, _, _ = study.a._branch_value(study.M, row["q"], width, parity)
                for (i, j), v in zip(study.STAR, vectors):
                    if j < 0:
                        i, j = -i, -j
                    np.testing.assert_allclose(w @ v + d[i, j]*v, gain*v, atol=1e-13, rtol=0.)

    def test_run_archive(self):
        data = study.json.loads((study.ROOT / "reports/bressloff-aperture-runs.json").read_bytes())
        self.assertFalse(data["global_stability_claim"])
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["finest"], {"n": 17, "dt": 1.})
        self.assertEqual([x["degrees"] for x in data["rows"]], list(study.a.ANGLES))
        self.assertLess(data["native_60_operator_error"], 1.e-14)
        for row in data["rows"]:
            self.assertLess(row["linear_error"], 1.e-10)
            self.assertLess(row["finest_linear_error"], 1.e-10)
            self.assertEqual([x["seed"] for x in row["pairs"]], list(study.SEEDS))
            for pair in row["pairs"]:
                self.assertLess(pair["dt_change"], .001)
                self.assertTrue(0 < pair["grid_change_13_17"] < .001 < pair["grid_change"])
                for key in ("base", "half_step", "wider", "finest"):
                    r = pair[key]
                    self.assertLess(abs(r["growth"] - .01), 1.e-6)
                    self.assertEqual([t["time"] for t in r["trajectory"]], list(study.TIMES))
                    for t in r["trajectory"]:
                        self.assertTrue(0 <= t["star_share"] <= 1+1e-12)
                        self.assertAlmostEqual(sum(t["power_split"]), 1.)
                        self.assertTrue(0 <= t["even_fraction"] <= 1+1e-12)
