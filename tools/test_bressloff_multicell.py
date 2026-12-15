import json
from pathlib import Path
import unittest

import bressloff_multicell as multi
from bressloff_emergence import build, step
from bressloff_sidebands import sectors
import numpy as np
from scipy.fft import irfft2, rfft2


class MultiCellTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sheet = multi.Rectangle(.25, 13, 24)

    def test_retains_unequal_solution_after_hexagon_comparison(self):
        h = self.sheet
        x, y, z = h.waves.real @ h.z.ravel()/h.size
        self.assertAlmostEqual(x/y, .25, places=7)
        self.assertAlmostEqual(y, z, places=10)
        self.assertTrue(.000902 < h.mu/h.c["critical_mu"]-1 < .000904)
        self.assertAlmostEqual(multi.Sector(h, 1, 0, 0).leading()[0], 0., delta=1.e-9)

    def test_shifted_operator_on_even_and_odd_tiled_grids(self):
        h = self.sheet
        rng = np.random.default_rng(42)
        for d in (2, 3):
            local, diagonal = build(dict(h.c, n=h.n*d, cells=d))
            u = np.tile(h.z, (d, d, 1))
            root = 1/(np.cosh(u)-.01*np.sinh(u))
            for i, j in [(0, 0), *sectors(d)]:
                block = multi.Sector(h, d, i, j)
                v = rng.standard_normal(h.shape)
                w = block.lift(v)
                a = root*w
                y = irfft2(rfft2(a, axes=(0, 1))*diagonal, s=a.shape[:2], axes=(0, 1))
                direct = h.mu*root*(a@local+y)-w
                np.testing.assert_allclose(direct, block.lift(block.action(v)), atol=3.e-13)

    def test_lift_and_nonlinear_rate(self):
        for d, j in ((2, 0), (3, 1)):
            block = multi.Sector(self.sheet, d, 1, j)
            rate, _, v = block.leading()
            check = multi.probe(block, v, rate, steps=4)
            self.assertLess(check["absolute_error"], 1.e-8)
            self.assertGreater(check["lift_norm"], .7)
            self.assertLess(check["tiled_residual"], 1.e-9)

    def test_slanted_tiling_matches_unrestricted_nonlinear_step(self):
        h, d = self.sheet, 5
        x = .1*np.random.default_rng(42).standard_normal((d, *h.shape))

        def unfold(a):
            return np.concatenate([np.concatenate([a[(2*i+j) % d] for j in range(d)], axis=1)
                                   for i in range(d)], axis=0)

        kernel = build(dict(h.c, n=h.n*d, cells=d))
        actual = multi.strip_stepper(h, d)(x)
        expected = step(unfold(x)[None], kernel, h.mu, 1., h.bias)[0]
        np.testing.assert_allclose(unfold(actual), expected, atol=1.e-13, rtol=0.)

    def test_long_wave_growth(self):
        row = multi.strip_probe(self.sheet, 129, steps=2)
        self.assertGreater(row["predicted"], 1.e-8)
        self.assertAlmostEqual(row["observed"], row["predicted"], delta=1.e-9)

    def test_scan_residue_counts(self):
        rows, checks = multi.scan(self.sheet, (2, 3))
        for row in rows:
            self.assertEqual(sum(r["multiplicity"] for r in row["sectors"]), row["cells"]**2-1)
            self.assertEqual(row["leading"], max(r["rate"] for r in row["sectors"]))
            self.assertLess(row["leading"], 0.)
        self.assertEqual(len(checks), 2)

    def test_refined_sign_change(self):
        data = json.loads((Path(__file__).resolve().parents[1]
                           /"reports"/"bressloff-multicell.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual({f["ratio"] for f in data["fields"]}, {.25, .5})
        for field in data["fields"]:
            self.assertLess(field["leading_rate"], 0.)
            self.assertEqual([r["cells"] for r in field["scan"]], list(range(2, 9)))
            for row, check in zip(field["scan"], field["refinement"], strict=True):
                self.assertLess(row["leading"], 0.)
                self.assertEqual(row["residue"], check["residue"])
                self.assertAlmostEqual(row["leading"], check["rate"], delta=1.e-8)
            for n in (17, 19):
                by_size = {r["cells"]: r["rate"] for r in field["long_waves"]
                           if r["n"] == n and r["residue"] == [2, 1]}
                self.assertLess(by_size[48], 0.)
                self.assertGreater(by_size[96], 0.)
                self.assertGreater(by_size[192], 0.)
                lo, hi = field["bracket"]
                self.assertEqual(hi, lo+1)
                self.assertLess(by_size[lo], 0.)
                self.assertGreater(by_size[hi], 0.)
            self.assertGreater(field["strip_probe"]["observed"], 0.)
