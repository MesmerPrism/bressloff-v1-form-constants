import json
import unittest

import bressloff_translations as study
import numpy as np


class TranslationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = study.b.Hexagon("even", 9, 24)
        cls.a = study.pad.Padded(cls.h, 18)
        cls.u = .3*np.random.default_rng(42).standard_normal(cls.h.mode.shape)

    def test_derivatives_and_noninteger_translation(self):
        x, y = 2*np.pi*np.indices((9, 9))/9
        z = (3*x-4*y)[:, :, None]
        np.testing.assert_allclose(study.translate(np.cos(z), (.223, -.104)),
                                   np.cos(z+3*.223+4*.104), atol=1.e-13)
        for axis, k in enumerate((3, -4)):
            np.testing.assert_allclose(study.derivative(np.cos(z), axis),
                                       -k*np.sin(z), atol=1.e-13)

    def test_dense_alias_sum_has_signed_frequency_offsets(self):
        # Frequencies (2+p,1-p) alias onto (2,1) under p samples.
        n, p, dense = 9, 18, 54
        x, y = 2*np.pi*np.indices((dense, dense))/dense
        g = np.sin((2+p)*x+(1-p)*y)[:, :, None]
        coeff = np.fft.fft2(g, axes=(0, 1), norm="forward")
        x, y = 2*np.pi*np.indices((n, n))/n
        expected = p*np.cos(2*x+y)[:, :, None]
        dx, dy = study.fold(coeff, p, n)
        np.testing.assert_allclose(dx, expected, atol=1.e-12)
        np.testing.assert_allclose(dy, -expected, atol=1.e-12)

    def test_native_action_and_identity(self):
        a, u = self.a, self.u
        f, du, jdu, df, alias, weighted = study.generator(a, u)
        np.testing.assert_allclose(f, a.rhs(u), atol=1.e-14)
        slope = study.b.response(a.lift(u), a.h.bias)[1]
        for i in range(2):
            np.testing.assert_allclose(jdu[i], a.derivative(du[i], slope), atol=1.e-14)
            np.testing.assert_allclose(weighted[i], a.project(slope*a.lift(du[i])), atol=1.e-14)
            np.testing.assert_allclose(jdu[i], df[i]+alias[i], atol=2.e-14)
            self.assertGreater(np.linalg.norm(alias[i]), .001)

    def test_weighted_projection_matches_padded_coordinates(self):
        a, u = self.a, self.u
        row = study.measure(a, u)
        mat, scale = study.spec.linearize(a, u)
        q = study.spec.translations(a.lift(u), scale)
        action = np.stack([mat@v-v for v in q.T], axis=1)
        ref = np.linalg.eigvalsh(q.T@action)
        np.testing.assert_allclose(row["rates"], ref, atol=1.e-13)
        np.testing.assert_allclose(row["residuals"], np.linalg.norm(action, axis=0), atol=1.e-13)

    def test_grid_translation_control(self):
        a, u = self.a, self.u
        row = study.shift_test(a, u, a.rhs(u), (2*np.pi/a.p, -4*np.pi/a.p))
        self.assertLess(row["commutator_max"], 1.e-13)
        off = study.shift_test(a, u, a.rhs(u), (np.pi/a.p, 0.))
        self.assertGreater(off["commutator_max"], 1.e-5)

    def test_derivative_of_shift_commutator(self):
        a, u = self.a, self.u
        f, _, _, _, alias, _ = study.generator(a, u)
        eps = 1.e-5

        def comm(t):
            return a.rhs(study.translate(u, (t, 0.)))-study.translate(f, (t, 0.))

        diff = (comm(eps)-comm(-eps))/(2*eps)
        np.testing.assert_allclose(diff, alias[0], atol=1.e-9, rtol=0.)

    def test_report(self):
        path = study.b.ROOT/"reports/bressloff-translations.json"
        data = json.loads(path.read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual([r["p"] for r in data["matched"]], list(study.SAMPLES))
        self.assertEqual([r["p"] for r in data["fixed"]], [*study.SAMPLES, study.DENSE])
        for row in data["matched"]:
            self.assertLess(row["residual"], 5.e-12)
            self.assertLess(row["archive"]["projection_error"], 1.e-13)
            self.assertLess(row["archive"]["residual_error"], 1.e-13)
        for row in data["matched"]+data["fixed"]:
            self.assertLess(row["shifts"]["grid"]["commutator_max"], 1.e-13)
            for axis in row["axes"]:
                self.assertLess(axis["closure"], 1.e-13)
                if row["p"] != study.DENSE:
                    self.assertLess(axis["fold_error"], 5.e-13)
        early, late = data["matched"][0], data["matched"][-1]
        self.assertGreater(early["shifts"]["half_x"]["commutator_max"], 1.e-10)
        self.assertLess(late["shifts"]["half_x"]["commutator_max"], 1.e-13)
