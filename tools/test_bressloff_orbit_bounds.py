import unittest

import numpy as np
from bressloff_orbit_distance import symmetries, rotated_coefficients
import bressloff_orbit_bounds as study


class OrbitBoundsTests(unittest.TestCase):
    def test_tied_periodic_maxima_straddling_grid_cells(self):
        c = np.zeros((9,9),complex)
        c[4,4] = -.12
        c[7,4] = np.exp(1j*.328)*.4
        c[4,6] = np.exp(-1j*1.72)*.31
        row = study.bound(c,grid=32,depth=16)
        self.assertLessEqual(row["lower"],.59)
        self.assertGreaterEqual(row["upper"],.59)
        self.assertLess(row["upper"]-row["lower"],1e-10)
        self.assertGreaterEqual(row["survivors"],6)

    def test_rotated_cross_modes_and_lost_norm(self):
        rng = np.random.default_rng(832)
        x,y = rng.normal(size=(2,9,9,6))+1j*rng.normal(size=(2,9,9,6))
        for action in symmetries(6):
            expected = rotated_coefficients(y,np.array(action["matrix"]),action["axes"])
            np.testing.assert_allclose(study.cross(x,y,action),np.mean(x.conj()*expected,axis=2))
        # One field is constant. Every translation of the other is orthogonal.
        a = np.ones((9,9,6))
        i,j = np.indices((9,9))
        b = np.broadcast_to(np.cos(8*np.pi*(i-j)/9)[...,None],a.shape)
        result = study.distances(a,b,grid=32,depth=5)
        self.assertLessEqual(result["lower"],np.sqrt(1.5))
        self.assertGreaterEqual(result["upper"],np.sqrt(1.5))

    def test_constant_and_invalid(self):
        row = study.bound(np.zeros((5,5)),grid=16)
        self.assertEqual(row["upper"],0.)
        with self.assertRaises(ValueError):
            study.bound(np.ones((6,6)),grid=32)
        with self.assertRaises(ValueError):
            study.distances(np.zeros((9,9,6)),np.zeros((9,9,6)))

    def test_grid_refinement_is_consistent(self):
        x,y = np.random.default_rng(234).normal(size=(2,9,9,6))
        coarse = study.distances(x,y,grid=32,depth=2)
        fine = study.distances(x,y,grid=64,depth=12)
        self.assertLessEqual(coarse["lower"],fine["upper"])
        self.assertLessEqual(fine["lower"],coarse["upper"])
        self.assertLess(fine["upper"]-fine["lower"],1.e-9)
