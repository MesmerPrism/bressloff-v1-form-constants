import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("even_bandwidth", HERE / "bressloff_even_bandwidth.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TestEvenCluster(unittest.TestCase):
    def test_bandwidth_contract_is_n81_and_has_three_hashes(self):
        self.assertEqual(module.RETAINED_N, 81)
        self.assertEqual(module.FIELD_DIRECTORY, "Figure38-124/positive_odd_bandwidth")
        self.assertEqual(len(module.EXPECTED), 3)

    def test_all_four_assignments_rejects_nonfour_modes(self):
        with self.assertRaises(ValueError):
            module.all_four_assignments([np.ones(3)] * 3, [np.ones(3)] * 4)


    def test_all_four_assignments_and_singular_values(self):
        eye = np.eye(4)
        result = module.all_four_assignments(list(eye), list(eye))
        self.assertEqual(result["permutation"], [0, 1, 2, 3])
        self.assertGreater(min(result["overlaps"]), .99)
        self.assertTrue(np.allclose(module.subspace_singular_values(list(eye), list(eye)), [1., 1.]))


    def test_nonorthogonal_same_subspace_returns_one(self):
        left = np.eye(4)
        right = np.eye(4)
        right[:, 1] = right[:, 1] + 0.4 * right[:, 2]
        right[:, 2] = right[:, 2] - 0.3 * right[:, 1]
        self.assertTrue(np.allclose(module.subspace_singular_values(list(left), list(right)), [1., 1.]))


    def test_cluster_excludes_first_and_fourth_modes(self):
        left = np.eye(4)
        right = np.eye(4)
        right[0, 0] = 0.0
        right[3, 3] = 0.0
        self.assertTrue(np.allclose(module.subspace_singular_values(list(left), list(right)), [1., 1.]))


    def test_rank_deficiency_rejected(self):
        left = np.eye(4)
        right = np.eye(4)
        right[:, 2] = right[:, 1]
        with self.assertRaises(ValueError):
            module.subspace_singular_values(list(left), list(right))


    def test_nonfinite_rejection(self):
        with self.assertRaises(ValueError):
            module.reject_nonfinite([1., np.nan])


    def test_pause_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            marker = Path(temp) / "PAUSE"
            marker.write_text("stop")
            with self.assertRaises(RuntimeError):
                module.check_pause([marker])


if __name__ == "__main__":
    unittest.main()
