import json
import unittest

import numpy as np
import bressloff_oversample as op


class OversampleTests(unittest.TestCase):
    def test_alignment_preserves_ratio_but_rejects_wrong_gain(self):
        state=op.st.half_cell(self.u)
        first=dict(x=.2, excess=.10, native_y=-.5)
        other=dict(x=.2, excess=.10, native_y=.5)
        diff=op.compare(state,first,self.u,other)
        self.assertLess(diff["field"],1.e-12)
        self.assertLess(diff["wave"],1.e-12)
        with self.assertRaises(ValueError):
            op.compare(state,first,self.u,dict(other,excess=.11))

    def test_projected_equations_with_independent_interpolation(self):
        a=op.Padded(self.h,30)
        u=op.b.even(self.u)
        self.assertLess(np.max(abs(a.rhs(u)-op.independent_rhs(a,u))),2.e-14)

    def test_archived_evidence(self):
        data=json.loads((op.b.ROOT/"reports/bressloff-oversample.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(len(data["fixed"]),5)
        for name in op.NAMES:
            path=data["fixed"][name]
            self.assertEqual([x["p"] for x in path],list(op.GRIDS))
            self.assertLess(path[0]["residual"],5.e-13)
            self.assertGreater(path[-1]["residual"],.003)
            self.assertGreater(path[0]["off_grid_defect"],.003)
            self.assertLess(path[-1]["off_grid_defect"],1.e-11)
        rows=data["corrections"]
        self.assertEqual(len(rows),7)
        for row in rows:
            self.assertTrue(row["solved"])
            self.assertLess(row["field"]["residual"],5.e-12)
            self.assertLess(row["independent_residual"],5.e-12)
            if row["p"]==198:
                self.assertLess(row["vs_restart"]["field"],1.e-9)
        self.assertLess(rows[-1]["change"]["field"],1.e-9)
        self.assertAlmostEqual(rows[-1]["field"]["ratio"],.01723232,places=7)

    def test_padded_residual_required(self):
        h=op.st.cell(17)
        p=op.b.restart(op.b.Solver(h),op.b.anchors("small"))[-1]
        a=op.Padded(h,34,p.e)
        with self.assertRaises(ArithmeticError):
            op.correction_observation(a,p.u)
        u,_=op.correct(a,op.b.Solver(h),p.u)
        row=op.correction_observation(a,u)
        self.assertAlmostEqual(row["ratio"],p.x/p.y,delta=.001)
        self.assertLess(row["residual"],2.e-13)
        self.assertGreater(row["collocation_residual"],row["residual"])
        rev=op.correction_observation(a,op.st.half_cell(u))
        self.assertAlmostEqual(row["native_y"],-rev["native_y"])
        self.assertAlmostEqual(row["ratio"],rev["ratio"])

    def test_matched_gain_and_separate_bandwidth_check(self):
        data=json.loads((op.b.ROOT/"reports/bressloff-oversample.json").read_bytes())
        old=json.loads((op.b.ROOT/"reports/bressloff-arc-turn99.json").read_bytes())
        gain=old["branch"][11]["excess"]
        self.assertEqual([r["field"]["excess"] for r in data["path"]],[gain,.099,.09875])
        self.assertEqual([r["name"] for r in data["repeats"]],["arc","other"])
        for r in data["repeats"]:
            self.assertEqual(r["field"]["excess"],gain)
            self.assertLess(r["vs_path"]["field"],1.e-9)
        self.assertEqual([(r["n"],r["p"]) for r in data["cutoff"]],[(85,255),(117,351)])
        for r in data["cutoff"]:
            self.assertGreater(r["change"]["field"],1.e-3)
            self.assertFalse(r["change"]["within"])
        for r in data["cutoff"]+data["path"]+data["repeats"]:
            self.assertLess(r["independent_residual"],5.e-12)
            self.assertGreater(r["field"]["collocation_residual"],1.e-3)

    def test_limit_is_reported(self):
        with self.assertRaises(ArithmeticError):
            op.correct(op.Padded(self.h,30),op.b.Solver(self.h),self.u,limit=0)

    def test_commutator_and_noninteger_control(self):
        half=op.shift(self.u,np.pi)
        np.testing.assert_allclose(half,op.st.half_cell(self.u),atol=2.e-14)
        u=op.shift(op.shift(self.u,op.OFFSET),-op.OFFSET)
        np.testing.assert_allclose(u,self.u,atol=2.e-14)
        native,padded=op.sample(self.h,self.u,(15,30))
        self.assertGreater(native["half_defect"],1.e-5)
        self.assertLess(padded["half_defect"],1.e-12)
        self.assertGreater(padded["off_grid_defect"],1.e-7)
        self.assertGreater(native["rhs_change"],0.)
        self.assertEqual(padded["rhs_change"],0.)

    @classmethod
    def setUpClass(cls):
        cls.h=op.b.Hexagon("even",15,24)
        cls.u=np.random.default_rng(42).normal(size=cls.h.mode.shape)

    def test_padding_and_normalization(self):
        for p in (15,22,30,45):
            a=op.Padded(self.h,p)
            v=a.lift(self.u)
            self.assertEqual(v.shape,(p,p,24))
            np.testing.assert_allclose(v, op.b.interpolate(self.u,v.shape),atol=2.e-14)
            np.testing.assert_allclose(a.project(v), self.u, atol=1.e-14)
            z=np.random.default_rng(3).normal(size=v.shape)
            self.assertAlmostEqual(np.mean(v*z),np.mean(self.u*a.project(z)),places=14)
            np.testing.assert_allclose(a.kernel(z),a.lift(self.h.apply(a.project(z))),atol=1.e-14)
            np.testing.assert_allclose(a.rhs(self.u),a.mu*self.h.apply(a.project(
                op.b.response(v,self.h.bias)[0]))-self.u,atol=1.e-14)
        with self.assertRaises(ValueError):
            op.Padded(self.h,14)

    def test_native_reference_and_high_mode(self):
        a=op.Padded(self.h,15)
        y=op.b.response(self.u,self.h.bias)[0]
        np.testing.assert_allclose(a.rhs(self.u),a.mu*self.h.apply(y)-self.u,atol=5.e-15)
        a=op.Padded(self.h,30)
        z=np.cos(2*np.pi*12*np.arange(30)/30)[:,None,None]*np.ones((1,30,24))
        self.assertLess(np.max(abs(a.kernel(z))),1.e-13)

    def test_analytic_derivative(self):
        a=op.Padded(self.h,30)
        v=np.random.default_rng(66).normal(size=self.u.shape)
        d=1.e-5
        slope=op.b.response(a.lift(self.u),self.h.bias)[1]
        np.testing.assert_allclose(a.derivative(v,slope),(a.rhs(self.u+d*v)-a.rhs(self.u-d*v))/(2*d),
                                   atol=1.e-9,rtol=1.e-8)

    def test_correct_in_inversion_subspace(self):
        a=op.Padded(self.h,30)
        u=op.b.even(self.u)*1.e-4
        v,history=op.correct(a,op.b.Solver(self.h),u)
        self.assertLess(np.max(abs(a.rhs(v))),5.e-12)
        self.assertLess(np.max(abs(v)),1.e-8)
        self.assertLess(history[-1],history[0])
