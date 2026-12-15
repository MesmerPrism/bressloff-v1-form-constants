import unittest

import numpy as np

import bressloff_omitted_modes as om


class OmittedTests(unittest.TestCase):
    def test_outward_changes(self):
        cost = om.lower_energy_contribution
        self.assertAlmostEqual(cost(.01, .01, 0), .999*.0001)
        self.assertLess(cost(.01,.008,.001), cost(.01,.008,0))
        self.assertLessEqual(cost(.01,.0001,.001),0)
        with self.assertRaises(ValueError):
            cost(.002,.003,0)

    def test_alias_guard(self):
        self.assertLess(om.tile_error(279,7*279,.0192,1.4),.00003)
        self.assertGreater(om.tile_error(279,5*279,.0192,1.4),.00003)
        with self.assertRaises(ValueError):
            om.tile_error(279,279,.0192,1.4)

    def test_exact_plane_wave_outside_square(self):
        rng = np.random.default_rng(116)
        m = 12
        field = np.zeros((5,5,m))
        vec = rng.normal(size=field.shape)
        a,b = om.measure(field, vec, 15)
        self.assertLess(a, 1.e-13)
        self.assertLess(b, 1.e-13)
        field = .3*np.cos(np.arange(5)[:,None,None]*4*np.pi/5)*np.ones_like(field)
        vec = np.zeros_like(field)
        vec[2,2,:]=np.cos(2*np.pi*np.arange(m)/m)
        a,b = om.measure(field, vec, 35)
        self.assertGreater(a,.01)
        self.assertAlmostEqual(a,b,places=12)
        vec[2,2,:]=np.cos(4*np.pi*np.arange(m)/m)
        a,b = om.measure(field, vec, 35)
        self.assertGreater(a,.01)
        self.assertLess(b,1e-14)
