from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import bressloff_oversample_stability as study
import numpy as np


class OversampledStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h = study.b.Hexagon("even", 9, 24)
        cls.op = study.Padded(h, 18)
        cls.u = .08*h.mode

    def test_symmetric_padded_operator_and_native_derivative(self):
        op, u = self.op, self.u
        mat, scale = study.linearize(op, u)
        self.assertEqual(scale.shape, (18, 18, 24))
        rng = np.random.default_rng(42)
        a, b = rng.standard_normal((2, scale.size))
        self.assertAlmostEqual(a@(mat@b), b@(mat@a), places=10)
        v = rng.standard_normal(u.shape)
        w = (scale*op.lift(v)).ravel()
        action = ((mat@w)-w).reshape(scale.shape)/scale
        diff = (op.rhs(u+1.e-6*v)-op.rhs(u-1.e-6*v))/2.e-6
        np.testing.assert_allclose(op.project(action), diff, atol=1.e-9, rtol=0.)

    def test_full_and_even_uniform_rates(self):
        # Test leading rates without a translation basis at the zero field.
        op, u = self.op, np.zeros_like(self.u)
        mat, scale = study.linearize(op, u)
        for even in (False, True):
            with self.subTest(even=even):
                rate, v, err = next(study.eigenpairs(mat, scale.shape, even, 1))
                self.assertAlmostEqual(rate, .1, places=10)
                self.assertLess(err, 1.e-9)
                check = study.native_check(op, u, v, scale, rate)
                self.assertLess(check["finite_difference_residual"], 1.e-8)
                self.assertLess(check["lift_error"], 1.e-8)
                if even:
                    z = v.reshape(scale.shape)
                    np.testing.assert_allclose(z, study.b.even(z), atol=1.e-10)

    def test_stationarity_checked_before_spectrum(self):
        with self.assertRaisesRegex(ArithmeticError, "stationary"):
            study.observe(self.op, self.u)

    def test_inversion_and_translation(self):
        op, u = self.op, self.u
        mat, scale = study.linearize(op, u)
        q = study.translations(op.lift(u), scale)
        self.assertEqual(q.shape, (scale.size, 2))
        np.testing.assert_allclose(q.T@q, np.eye(2), atol=1.e-13)
        rate, vector, residual = next(study.eigenpairs(mat, scale.shape, True, 1))
        self.assertLess(np.linalg.norm(q.T@vector), 1.e-10)
        self.assertLess(residual, 1.e-9)

    def test_corrected_small_field_detects_nontranslation_instability(self):
        h = self.op.h
        op = study.Padded(h, 18, excess=.001)
        start = h.mode*h.cubic(.001)["cubic_amplitude"]
        with redirect_stdout(io.StringIO()):
            u, _ = study.pad.correct(op, study.b.Solver(h), start)
            row = study.analyze(op, u)
        self.assertGreater(row["full"][0]["rate"], 1.e-5)
        self.assertAlmostEqual(row["full"][0]["rate"], row["even"]["rate"], places=9)
        self.assertLess(max(row["translations"]["residuals"]), 1.e-8)
        self.assertLess(row["even"]["translation_share"], 1.e-12)
        self.assertGreater(row["full"][2]["translation_share"], .99)

    def test_source_reference_rejects_another_field(self):
        row = dict(x=.003, y=.21, native_y=-.21, ratio=.017, mode_rms=.004, residual=1.e-14)
        with self.assertRaises(ValueError):
            study.check_reference(row, dict(row, ratio=.015))
        with self.assertRaises(ValueError):
            study.check_reference(row, dict(row, native_y=.21))

    def test_check_sign_against_both_residuals(self):
        test = dict(rate=1.e-12, eigen_residual=1.e-11, finite_difference_residual=2.e-10)
        self.assertEqual(study.sign(test), "unresolved")
        self.assertEqual(study.sign(dict(test, rate=-1.e-10)), "unresolved")
        self.assertEqual(study.sign(dict(test, rate=-1.e-3)), "negative")
        self.assertEqual(study.sign(dict(test, rate=1.e-8)), "positive")

    def test_archived_evidence(self):
        path = study.b.ROOT/"reports/bressloff-oversample-stability.json"
        data = json.loads(path.read_bytes())
        refs = study.references()
        self.assertEqual(data["format"], "bressloff-oversample-stability-v1")
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertLess(data["lower_vs_restart_198"], 1.e-10)
        self.assertEqual([(r["name"], r["p"]) for r in data["rows"]], list(study.CASES))
        self.assertEqual([(r["n"], r["p"]) for r in data["rows"] if r["name"] == "cutoff"],
                         [(117, 351)])
        for row in data["rows"]:
            key = row["name"], row["p"]
            with self.subTest(key=key):
                study.check_reference(row["field"], refs[key])
                self.assertLess(row["field"]["residual"], 5.e-12)
                self.assertEqual(len(row["full"]), 3)
                self.assertEqual(row["even"]["sign"], "negative")
                for mode in row["full"]+[row["even"]]:
                    self.assertLess(mode["eigen_residual"], 1.e-9)
                    self.assertLess(mode["lift_error"], 1.e-8)
                    self.assertLess(mode["finite_difference_residual"], 1.e-8)
                    self.assertEqual(study.sign(mode), mode["sign"])
                self.assertAlmostEqual(row["full"][2]["rate"], row["even"]["rate"], places=8)
                for mode in row["full"][:2]:
                    self.assertGreater(mode["translation_share"], .99999)
                    expected = "positive" if row["p"] == 198 else "unresolved"
                    self.assertEqual(mode["sign"], expected)

    def test_native_field_archive(self):
        names = ["restart-198.npy", "lower-198.npy", "restart-297.npy",
                 "restart-396.npy", "cutoff-117.npy"]
        with TemporaryDirectory() as folder:
            path = Path(folder)/"input.zip"
            with ZipFile(path, "w") as archive:
                for i, name in enumerate(names):
                    buffer = io.BytesIO()
                    np.save(buffer, np.array([i]))
                    archive.writestr(name, buffer.getvalue())
            loaded = study.load_states(path, self.op.h)
        self.assertEqual([int(v[0]) for v in loaded.values()], list(range(len(names))))
