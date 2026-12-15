import unittest

import numpy as np

import bressloff_switched_growth as study


class SwitchedGrowthTests(unittest.TestCase):
    def test_projector_removes_two_independent_translations(self):
        t = np.array([[1., 0.], [0., 1.], [1., 1.]])
        q = study.orthogonal_projector(t)
        self.assertEqual(q.shape, (3, 2))
        self.assertLess(np.linalg.norm(q.T @ q - np.eye(2)), 1.e-12)
        self.assertLess(np.linalg.norm(q - q @ (q.T @ q)), 1.e-12)

    def test_projector_rejects_rank_loss(self):
        with self.assertRaises(ValueError):
            study.orthogonal_projector(np.ones((4, 2)))

    def test_field_shape_and_metadata_are_explicit(self):
        with self.assertRaises(ValueError):
            study.analyze(np.zeros((45, 45, 47)))
        self.assertEqual(study.RESPONSE_FACTORS, (3, 5))
        self.assertEqual(study.N, 45)
        self.assertEqual(study.M, 48)


if __name__ == "__main__":
    unittest.main()
