import unittest

import numpy as np
from coupled_benchmark import spectrum, paired, decision


class BenchmarkTests(unittest.TestCase):
    def test_spectral_bands(self):
        for size in (192,400):
            angle = np.arange(size)[None,:]*2*np.pi/size
            wave = lambda k: np.broadcast_to(np.cos(k*angle), (size,size))
            self.assertLess(spectrum(wave(5))[0], .001)
            self.assertGreater(spectrum(wave(19))[1], .999)
            self.assertEqual(spectrum(wave(0)), (0.,0.))
            self.assertAlmostEqual(spectrum(wave(14))[0], spectrum(4+wave(14)*.3)[0])
            self.assertLess(spectrum(wave(14))[1], .01)

    def test_paired(self):
        x = np.array([[1.,0.,1.],[2.,1.,0.],[8.,7.,6.]])
        result=paired(x)
        self.assertEqual(result["ci95"], [1.,1.])
        self.assertEqual(result["difference"],1.)
        with self.assertRaises(ValueError):
            paired(x[:,:2])

    def test_direction_rule(self):
        self.assertEqual(decision(False, .2, [[1,2],[1,2]]), "unresolved_model")
        self.assertEqual(decision(True, .2, [[1,2],[-1,2]]), "uncertain_observations")
        self.assertEqual(decision(True, .2, [[1,2],[-2,-1]]), "conflicting_observations")
        self.assertEqual(decision(True, -.2, [[1,2],[1,2]]), "opposite")
        self.assertEqual(decision(True, .2, [[1,2],[1,2]]), "same_direction")
