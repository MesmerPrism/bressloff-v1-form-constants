import json
import unittest

import bressloff_arc as arc
import numpy as np


class Parabola(arc.Arc):
    scale=1.

    def linearize(self,w):
        x,e=w
        return np.array([x*x-e]),lambda a:2*x*a,np.array([1.]),lambda a:a


class ArcTests(unittest.TestCase):
    def test_exact_parabola_turn(self):
        solver=Parabola(None)
        w=np.array([.1,.01])
        t=solver.tangent(w,np.array([0.,-1.]))
        self.assertLess(t[-1],0)
        self.assertAlmostEqual(np.linalg.norm(t),1.)
        crossed=False
        for _ in range(7):
            q,d=solver.advance(w,t,.03)
            self.assertLess(abs(q[0]**2-q[1]),1.e-13)
            self.assertAlmostEqual(t@(q-w),.03,places=12)
            self.assertGreater(t@d,.98)
            if t[-1]<0<d[-1]:
                crossed=True
                refined=arc.refine(solver,(w,t),(q,d),5)
                self.assertEqual(len(refined),5)
                left,right=arc.bracket([(w,t),*refined,(q,d)])
                self.assertLessEqual(left[1][-1],0.)
                self.assertGreater(right[1][-1],0.)
                self.assertLess(np.linalg.norm(right[0]-left[0]),.001)
                with self.assertRaises(ValueError):
                    arc.refine(solver,(q,d),(w,t),2)
            w,t=q,d
        self.assertTrue(crossed)
        self.assertLess(w[0],0)
        with self.assertRaises(ValueError):
            solver.advance(w,t,0)

    def test_agrees_with_cell_on_regular_segment(self):
        h=arc.b.Hexagon("even",17,24)
        calc=arc.b.Solver(h)
        p=arc.b.restart(calc,arc.b.anchors("small"))[-1]
        solver=arc.Arc(calc)
        w=solver.pack(p.u,p.e)
        np.testing.assert_allclose(solver.field(w),p.u,atol=1.e-15)
        t=solver.tangent(w,solver.normal())
        self.assertLess(t[-1],0)
        q,d=solver.advance(w,t,.0001)
        self.assertLess(q[-1],p.e)
        self.assertLess(arc.b.residual(h,solver.field(q),q[-1]),2.e-13)
        other=calc.correct(p.u,q[-1])
        self.assertLess(arc.b.relative(solver.field(q),other.u),1.e-9)
        self.assertLess(solver.tangent_error(q,d),1.e-8)
        self.assertAlmostEqual(t@(q-w),.0001,places=12)
        middle=.5*(w[-1]+q[-1])
        u=arc.match_gain(solver,(w,t),(q,d),middle)
        self.assertLess(arc.b.residual(h,u,middle),1.e-13)
        with self.assertRaises(ValueError):
            arc.match_gain(solver,(w,t),(q,d),w[-1])
        with self.assertRaises(ArithmeticError):
            arc.describe(solver,(q,-d),(w,t))
        with self.assertRaises(ArithmeticError):
            arc.describe(solver,(q,d*2))
        with self.assertRaises(ValueError):
            arc.turn_summary(solver,[(w,t),(q,d)])
        match=arc.meet(solver,[(q,-d),(w,-t)],[(w,t),(q,d)],middle)
        self.assertAlmostEqual(match["relative_l2"],0.,places=10)
        self.assertAlmostEqual(match["forward"]["excess"],middle)
        with self.assertRaises(ValueError):
            arc.meet(solver,[(q,-d),(w,-t)],[(q,-d),(w,-t)],middle)

    def test_turn_and_equal_gain_evidence(self):
        root=arc.b.ROOT/"reports"
        report=json.loads((root/"bressloff-arc.json").read_bytes())
        grid=json.loads((root/"bressloff-arc-grid.json").read_bytes())
        self.assertEqual(report["format"],"bressloff-arc-v1")
        self.assertFalse(report["calibration_claim_allowed"])
        self.assertEqual(report["refinement"],grid["format"])
        for key,n,minimum,ratio in (("main",81,.09953297,.02122716),
                                     ("fine",85,.09927858,.02017367)):
            part=report[key]
            path=part["arc"]
            rows=path["rows"]
            self.assertEqual(path["n"],n)
            self.assertAlmostEqual(path["smallest_sample"],minimum,places=7)
            self.assertGreater(min(r["excess"] for r in rows),report["previous_reverse_target"])
            i,j=path["turn_indices"]
            self.assertEqual(j,i+1)
            self.assertTrue(all(r["de_ds"]<0 for r in rows[:j]))
            self.assertTrue(all(r["de_ds"]>0 for r in rows[j:]))
            self.assertTrue(all(r["alignment"]>.8 and r["step"]>0 for r in rows[1:]))
            self.assertTrue(all(r["tangent_error"]<1.e-8 and r["residual"]<5.e-13 for r in rows))
            self.assertLess(part["crossing_check"]["relative_l2"],1.e-9)
            poses=part["equal_gain"]
            self.assertAlmostEqual(poses["returned"]["ratio"],ratio,places=7)
            for name in ("lower","restart","returned"):
                self.assertEqual(poses[name]["excess"],.1)
                self.assertLess(poses[name]["residual"],5.e-13)
            for name in ("lower","restart"):
                old=grid["baseline"][name] if n==81 else grid["grids"][0][name]["field"]
                self.assertAlmostEqual(old["ratio"],poses[name]["ratio"],places=10)
            for name in ("pair","returned_vs_lower","returned_vs_restart"):
                d=poses[name]
                self.assertGreater(d["translation_lower_bound"],.001)
                self.assertLessEqual(d["translation_lower_bound"],d["field"])
        fine=report["fine"]
        self.assertLess(fine["join"]["relative_l2"],1.e-9)
        for side in ("forward","backward"):
            self.assertEqual(fine["join"][side]["excess"],.09936)
        self.assertFalse(fine["equal_gain"]["returned_transfer"]["within"])
        self.assertFalse(fine["returned_to_99"]["solved"])
        self.assertIn("Newton failed",fine["returned_to_99"]["failure"])
        self.assertNotIn("field",fine["returned_to_99"])
