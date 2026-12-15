import unittest

from bressloff_sidebands import Block, sectors, Sheet, tiled_operator, probe
import numpy as np


class SidebandsTest(unittest.TestCase):
    def test_self_conjugate_sine_perturbation(self):
        sheet = Sheet("even", 12, 24, .012)
        u, _ = sheet.solve()
        block = Block(sheet, u, 2, 1, 1)
        rate, _, v = block.leading()
        row = probe(block, u, v, rate, steps=4)
        self.assertLess(row["absolute_error"], 1.e-8)
        self.assertGreater(row["lift_norm"], .7)

    def test_growth_from_nonlinear_timestepping(self):
        sheet = Sheet("odd", 10, 24, .012)
        u, _ = sheet.solve()
        block = Block(sheet, u, 3, 1, 1)
        rate, _, v = block.leading()
        self.assertLess(rate, 0)
        row = probe(block, u, v, rate, steps=4)
        self.assertLess(row["absolute_error"], 1.e-8)

    def test_one_representative_per_conjugate_pair(self):
        for cells in range(2, 8):
            represented = {(0, 0)}
            for i, j in sectors(cells):
                self.assertNotIn((i, j), represented)
                represented.update({(i, j), (-i % cells, -j % cells)})
            self.assertEqual(len(represented), cells**2)

    def test_direct_tiling_including_nyquist(self):
        s = Sheet("odd", 10, 24, .012)
        u, _ = s.solve()
        for cells in (2, 3):
            direct = tiled_operator(s, u, cells)
            for i, j in [(0, 0), *sectors(cells)]:
                block = Block(s, u, cells, i, j)
                v = np.random.default_rng(42).standard_normal(s.shape)
                np.testing.assert_allclose(direct(block.lift(v)),
                                           block.lift(block.action(v)), atol=3.e-13)

    def test_base_cell_and_conjugacy(self):
        s = Sheet("even", 12, 24, .012)
        u, _ = s.solve()
        ref = s.spectrum(u)[0][0]["rate"]
        self.assertAlmostEqual(Block(s, u, 1, 0, 0).leading()[0], ref, delta=1.e-10)
        rates = [Block(s, u, 3, i, 0).leading()[0] for i in [1, 2]]
        self.assertAlmostEqual(*rates, delta=1.e-10)
