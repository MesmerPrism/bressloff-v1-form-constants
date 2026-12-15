import json
import unittest
import numpy as np
import bressloff_double as d


class DoubleTests(unittest.TestCase):
    def test_strip_agrees_with_independent_jacobian(self):
        h=d.b.Hexagon("even",15,24)
        a=d.op.Padded(h,45)
        u=d.b.even(np.random.default_rng(42).standard_normal(h.mode.shape))
        blk=d.Half(a,u)
        rng=np.random.default_rng(6)
        v,w=rng.normal(size=blk.root.shape),rng.normal(size=blk.root.shape)
        self.assertAlmostEqual(np.sum(v*blk.action(w)),np.sum(w*blk.action(v)),places=9)
        direction=d.expand(v)/np.tile(blk.root,(2,1,1))
        np.testing.assert_allclose(direction[:45],-direction[45:],atol=2.e-13)
        ref=d.full_rhs(a)
        base=np.tile(a.lift(u),(2,1,1))
        eps=1.e-6
        numeric=(ref(base+eps*direction)-ref(base-eps*direction))/(2*eps)
        actual=d.expand(blk.action(v))/np.tile(blk.root,(2,1,1))
        self.assertLess(d.b.relative(actual,numeric),1.e-8)

    def test_result(self):
        data=json.loads((d.b.ROOT/"reports/bressloff-double.json").read_bytes())
        self.assertFalse(data["calibration_claim_allowed"])
        self.assertEqual(data["shift"],[.5,0.])
        self.assertEqual(data["cells"],[2,1])
        self.assertEqual(data["retained"],[2*data["n"]+1,data["n"]])
        self.assertEqual(data["response"],[2*data["p"],data["p"]])
        self.assertEqual((data["n"],data["m"],data["p"],data["excess"]),(99,48,297,.1))
        d.spec.check_reference(data["field"],d.spec.references()["restart",297])
        for key in ("eigen_residual","finite_difference_residual","lift_error","base_residual"):
            self.assertLess(data[key],1.e-8)
        self.assertGreater(abs(data["rate"]),10*data["finite_difference_residual"])
