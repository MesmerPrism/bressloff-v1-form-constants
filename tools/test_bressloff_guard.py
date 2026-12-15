import unittest

import numpy as np
import bressloff_guard as v


class GuardTests(unittest.TestCase):
    def test_compression(self):
        def project(z):
            return np.array([0.,z[1],z[2]])
        y=v.recurrence(lambda x:np.array([.5,x[1]*.001,-x[2]*.7]),project,np.ones(3),200)
        self.assertEqual(y[0],0.)
        self.assertGreater(y[1],1.e5)
        self.assertLessEqual(abs(y[2]),1.)

    def test_archive(self):
        data=v.w.read("guard")
        r=v.assemble(data["vertices"])
        self.assertLess(r["conditional_miss_union"],.0001)
        self.assertEqual(r["vertices"],data["vertices"])
        self.assertFalse(data["calibration_claim_allowed"])
        with self.assertRaises(ValueError):
            v.assemble(data["vertices"][:2])
        data["vertices"][0]["weighted"]=1.e5
        with self.assertRaises(ValueError):
            v.assemble(data["vertices"])

    def test_weighted_polynomial_against_direct_symmetric_spectrum(self):
        # In weighted coordinates the compressed matrix is symmetric.
        # Keep a noncommuting slope and project out a non-coordinate vector.
        root=np.diag([.8,.93,.97])
        h=np.array([[-.2,.03,.07],[.03,-.35,.04],[.07,.04,-.43]])
        basis=np.linalg.qr(np.array([[1.,-2],[2,1],[1,1]]))[0]
        proj=basis@basis.T
        a=np.array([2.,-1.,3.])
        def action(x):
            return np.linalg.solve(root,h@root@x)
        def project(x):
            return np.linalg.solve(root,proj@root@x)
        eigen,rot=np.linalg.eigh(basis.T@h@basis)
        scale=(2*eigen-v.UPPER-v.LOWER)/(v.UPPER-v.LOWER)
        expected=(basis@rot)@(np.cos(50*np.arccos(scale))*(rot.T@basis.T@root@a))
        np.testing.assert_allclose(root@v.recurrence(action,project,a,50),expected,atol=1.e-12)
