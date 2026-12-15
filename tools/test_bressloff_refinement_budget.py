import unittest

import bressloff_refinement_budget as study


def endpoint(n, m, rate, residual, radius):
    return dict(n=n, m=m, rate=rate, residual=residual, radius=radius)


class BudgetTests(unittest.TestCase):
    def test_denominator_and_threshold(self):
        old = endpoint(315, 96, -.999, 1.e-6, 2.e-6)
        new = endpoint(351, 96, -1., 1.e-6, 3.e-6)
        row = study.compare(old, new)
        self.assertAlmostEqual(row["sampled"]["relative"],.001)
        self.assertEqual(row["integrated"]["classification"],"unresolved")
        self.assertGreater(row["integrated"]["relative_interval"][1],
                           row["sampled"]["relative_interval"][1])
        self.assertEqual(row["axis"],"space")

    def test_change_only_one_axis_and_increase_resolution(self):
        old = endpoint(243,96,-1.,1.e-8,1.e-7)
        for n,m in ((243,96),(279,120),(193,96),(243,48)):
            with self.assertRaises(ValueError):
                study.compare(old,endpoint(n,m,-1.,1.e-8,1.e-7))
        self.assertEqual(study.compare(old,endpoint(243,120,-1.,1.e-8,1.e-7))["axis"],"angle")

    def test_bad_radius(self):
        for radius in (1e-10,float("nan"),1.):
            with self.assertRaises(ValueError):
                study.compare(endpoint(243,96,-1.,1.e-8,1.e-7),
                              endpoint(243,120,-1.,1.e-8,radius))
