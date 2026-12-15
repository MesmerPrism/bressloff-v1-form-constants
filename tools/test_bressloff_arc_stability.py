import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import bressloff_arc_stability as stability
import numpy as np


class StabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = stability.b.Hexagon("even", 9, 24)
        cls.u = .08*cls.h.mode
        cls.mu = cls.h.c["critical_mu"]*1.10

    def test_symmetric_map_matches_nonlinear_derivative(self):
        h, u = self.h, self.u
        jac, scale = stability.linearize(h, u, self.mu)
        a, v = np.random.default_rng(42).standard_normal((2, u.size))
        self.assertAlmostEqual(a@(jac@v), (jac@a)@v, places=10)

        def rhs(z):
            return self.mu*h.apply(stability.b.response(z, h.bias)[0])-z

        shift = 1.e-6*v.reshape(u.shape)/scale
        centered = (rhs(u+shift)-rhs(u-shift))*scale/2.e-6
        np.testing.assert_allclose(jac@v, centered.ravel(), atol=1.e-9, rtol=0.)

    def test_translation_subspace(self):
        x, y = 2*np.pi*np.indices((9, 9))/9
        u = (np.cos(x)+2*np.sin(x-y))[:, :, None]
        scale = np.sqrt(1+.1*u)
        q = stability.translations(u, scale)
        np.testing.assert_allclose(q.T@q, np.eye(2), atol=1.e-13)
        for z in (np.sin(x), np.cos(x-y)):
            v = (z[:, :, None]*scale).ravel()
            np.testing.assert_allclose(q@(q.T@v), v, atol=1.e-13)

    def test_positive_eigenpair_and_midpoint_growth(self):
        # A weakly modulated background has a leading rate near 10%.
        h, u = self.h, self.u*1.e-6
        result, direction = stability.leading(h, u, self.mu)
        self.assertAlmostEqual(result["leading_rate"], .10, places=9)
        self.assertLess(result["eigen_residual"], 1.e-9)
        self.assertGreater(result["projected_rayleigh"], .09)
        trial = stability.growth(h, u, self.mu, direction, result["leading_rate"])
        self.assertLess(trial["rate_error"], 1.e-8)

    def test_reject_swapped_solution(self):
        row = dict(ratio=.013, x=.001, y=.08, mode_rms=.002, excess=.10)
        with self.assertRaises(ValueError):
            stability.check_reference(row, dict(row, ratio=.020))

    def test_even_constraint_retains_full_eigenpair(self):
        h, u = self.h, self.u
        unrestricted, _ = stability.leading(h, u, self.mu)
        constrained, v = stability.leading(h, u, self.mu, even_only=True)
        np.testing.assert_allclose(stability.b.even(v), v, atol=1.e-10)
        self.assertLess(constrained["translation_share"], 1.e-18)
        self.assertLess(constrained["eigen_residual"], 1.e-9)
        self.assertLessEqual(constrained["leading_rate"], unrestricted["leading_rate"]+1.e-10)
        self.assertAlmostEqual(constrained["projected_rayleigh"], constrained["leading_rate"])

    def test_archive_maps_starts_and_routes(self):
        source = {(81, "lower"): "lower-81.npy", (93, "restart"): "four-restart-93.npy",
                  (99, "direct"): "direct-99.npy", (99, "returned"): "shifted-returned-99.npy",
                  (85, "mirror"): "mirror-returned-85.npy", (99, "mirror"): "mirror-returned-99.npy"}
        with TemporaryDirectory() as folder:
            path = Path(folder)/"test.zip"
            with ZipFile(path, "w") as archive:
                for i, filename in enumerate(source.values()):
                    buffer = io.BytesIO()
                    np.save(buffer, np.array([i]))
                    archive.writestr(filename, buffer.getvalue())
            loaded = stability.load_fields(path, source)
        self.assertEqual([int(loaded[key][0]) for key in source], list(range(6)))

    def test_archived_sample(self):
        path = stability.b.ROOT/"reports/bressloff-arc-stability.json"
        data = json.loads(path.read_bytes())
        refs = stability.references()
        self.assertEqual(len(refs), 18)
        self.assertEqual(len(data["rows"]), 18)
        self.assertEqual(data["format"], "bressloff-arc-stability-v1")
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data, stability.report(data["rows"]))
        for row, key in zip(data["rows"], refs):
            with self.subTest(key=key):
                self.assertEqual((row["n"], row["name"]), key)
                self.assertAlmostEqual(row["ratio"], refs[key]["ratio"], places=10)
                self.assertAlmostEqual(row["mode_rms"], refs[key]["mode_rms"], places=10)
                self.assertLess(row["residual"], 5.e-13)
                self.assertGreater(row["leading_rate"], row["eigen_residual"])
                self.assertLess(row["inversion_even_share"], 1.e-12)
                self.assertGreater(row["growth"]["factor"], 1.)
                self.assertLess(row["even"]["translation_share"], 1.e-12)
                if key[1] == "mirror":
                    self.assertEqual(row["route"], "mirror")
                self.assertEqual(row["even"]["leading_rate"] > 0.,
                                 key[1] in ("restart", "returned", "mirror"))
                for mode in (row, row["even"]):
                    self.assertLess(mode["eigen_residual"], 1.e-9)
                    self.assertLess(mode["growth"]["rate_error"], 1.e-8)
                    self.assertAlmostEqual(mode["growth"]["observed_rate"],
                                           mode["leading_rate"], places=8)
