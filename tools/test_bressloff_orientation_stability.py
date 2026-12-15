import unittest

import numpy as np

import bressloff_orientation_stability as study


class OrientationTests(unittest.TestCase):
    def test_inversion_even_does_not_impose_axial_reflections(self):
        a=np.arange(5)[:,None,None]-2
        b=np.arange(5)[None,:,None]-2
        np.testing.assert_array_equal(study.even(a*b),a*b)
        np.testing.assert_array_equal(study.even(a+b),np.zeros((5,5,1)))

    def test_restricted_matches_symmetric_padded_operator(self):
        s=study.s
        a=s.op.Padded(s.b.Hexagon("even",9,24),27)
        u=s.b.even(np.random.default_rng(42).standard_normal(a.h.mode.shape))*.25
        row=study.measure(s.Field(a,u),(0,0))
        mat,scale=s.spec.linearize(a,u)
        expected=next(s.spec.eigenpairs(mat,scale.shape,True,1))[0]
        self.assertAlmostEqual(row["rate"],expected,places=9)
        self.assertLess(row["finite_difference_residual"],1.e-9)
        self.assertLess(row["odd_leak"],1.e-10)

    def test_archived_evidence(self):
        report=study.read("orientation-stability")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(len(report["rows"]),9)
        self.assertEqual(len(report["changes"]),6)
        self.assertEqual([r for r in report["rows"] if r["m"]==48],study.archived())
        for row in report["rows"]:
            self.assertLess(row["eigen_residual"],1.e-9)
            self.assertLess(row["finite_difference_residual"],1.e-8)
            self.assertEqual(row["sign"],study.s.spec.sign(row))
        self.assertEqual(report,study.report(report["rows"]))
        with self.assertRaises(ValueError):
            study.report(report["rows"][:-1])
        for error in ({"sign":"positive"},{"observed_rate":float("nan")},{"odd_leak":.01}):
            rows=list(report["rows"])
            rows[3]=dict(rows[3],**error)
            with self.assertRaises(ValueError):
                study.report(rows)
        for change in report["changes"]:
            def value(m):
                return next(r["rate"] for r in report["rows"] if
                            (r["m"],r["i"],r["j"])==(m,change["i"],change["j"]))
            a,b=value(change["previous_m"]),value(change["m"])
            self.assertLess(max(a,b),0.)
            self.assertAlmostEqual(change["rate_change"],b-a)
            self.assertAlmostEqual(change["decay_relative_change"],abs(b)/abs(a)-1)
