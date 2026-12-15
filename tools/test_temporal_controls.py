import unittest

import numpy as np
from temporal_controls import irregular, waveform


class ControlTest(unittest.TestCase):
    def test_equal_energy(self):
        for mode in "RNF":
            y = irregular(mode,2,200,"retinal")
            self.assertEqual(len(y),24000)
            self.assertAlmostEqual(y.mean(),.24,places=10)
        self.assertAlmostEqual(waveform("sine", 360, .8).mean(),.4)
        self.assertAlmostEqual(waveform("square", 360, .8).mean(),.4)

    def test_timing(self):
        x = irregular("R",1,200,"baseline")
        y = irregular("N",1,200,"baseline")
        np.testing.assert_allclose(x, np.roll(x,400), atol=1e-10)
        self.assertGreater(np.std(y - np.roll(y,400)),.05)
        np.testing.assert_allclose(x,irregular("R",1,400,"baseline")[::2],atol=1e-10)
