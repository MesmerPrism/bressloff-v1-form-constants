import unittest

import numpy as np

from bressloff_response_ritz import response_ritz


class ResponseRitzTests(unittest.TestCase):
    def test_noncommuting_kernel_and_positive_multiplier(self):
        rng = np.random.default_rng(42)
        m = np.diag(np.linspace(.5,1.5,12))
        a = rng.standard_normal((12,12))
        d = (a+a.T)/2
        op = d@m - np.eye(12)
        q = np.eye(12)[:,:2]
        result = response_ritz(lambda x:m@x,lambda x:op@x,q,
                               rng.standard_normal((12,3)),10)
        exact = np.linalg.eigvalsh((np.sqrt(m)@d@np.sqrt(m))[2:,2:])[-1]-1
        self.assertAlmostEqual(result["leading"]["ritz_rate"],exact,places=11)
        self.assertLess(result["leading"]["translation_share"],1e-22)
        self.assertLess(result["leading"]["projected_eigen_residual"],1e-12)
        self.assertGreater(result["leading"]["eigen_residual"],1e-5)
        self.assertTrue(np.all(np.diff(result["ritz_history"]) >= -1e-12))

    def test_rejects_wrong_metric(self):
        op = np.eye(6)
        op[2,3] = 1.
        with self.assertRaises(ArithmeticError):
            response_ritz(lambda x:x,lambda x:op@x,np.eye(6)[:,:2],np.eye(6)[:,2:],4)
