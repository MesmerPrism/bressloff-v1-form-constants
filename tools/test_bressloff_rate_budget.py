import unittest

import numpy as np
from bressloff_rate_budget import differences, propagate, schur_bound


class RateBudgetTests(unittest.TestCase):
    def test_intervals_cover_corners(self):
        for x,y,rx,ry in [(-.99,-1,.0002,.0002),(-.9999,-1,.0001,.0001),
                           (-1,-1,.001,.001)]:
            data = differences(x,y,rx,ry)
            lo,hi = data["relative_interval"]
            for i in (-1,1):
                for j in (-1,1):
                    d = abs((x+i*rx)-(y+j*ry))/abs(y+j*ry)
                    self.assertLessEqual(lo,d+1e-14)
                    self.assertLessEqual(d,hi+1e-14)
        self.assertEqual(differences(-.99,-1,.0002,.0002)["classification"],"above")
        self.assertEqual(differences(-.9999,-1,.0001,.0001)["classification"],"below")
        self.assertEqual(differences(-1,-1,.001,.001)["classification"],"unresolved")

    def test_propagation_is_sign_invariant(self):
        v = np.array([1.,0.])
        prior = dict(slope_floor=.6,slope_ceiling=1.1,metric_norm_sq=.8,
                     slope_operator_difference_3n_10n=.01,alias_10n=.001,
                     slope_vector_difference_3n_10n=.0001,aperture_operator_bound=.02,
                     aperture_vector_bound=.0002,connectivity_norm_bound=1.2)
        original = propagate(prior,v,v,1e-6)
        self.assertEqual(original,propagate(prior,-v,v,1e-6))
        self.assertLess(original["total_radius"],propagate(prior,v,np.array([.99,np.sqrt(1-.99**2)]),1e-6)["total_radius"])
        with self.assertRaises(ValueError):
            propagate(prior,v,2*v,1e-6)

    def test_completed_square_handles_nonzero_high_component(self):
        c = np.array([[.2,.1,.04],[.1,.5,.01],[.04,.01,.8]])
        z = np.array([1.,.04,-.05])
        exact = c[0,0] - c[0,1:] @ np.linalg.solve(c[1:,1:],c[1:,0])
        bounds = schur_bound(float(z@c@z),np.abs((c@z)[1:]),np.array([.48,.78]),0.)
        self.assertLessEqual(bounds["lower"],exact)
        self.assertGreaterEqual(bounds["upper"],exact)
        self.assertLess(bounds["penalty"],bounds["scalar_penalty"])
        with self.assertRaises(ValueError):
            schur_bound(1.,np.ones(2),np.array([.2,0]),0.)
