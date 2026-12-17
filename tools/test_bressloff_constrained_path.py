import importlib.util
from pathlib import Path
import unittest
import numpy as np

P = Path(__file__).with_name('bressloff_constrained_path.py')
spec = importlib.util.spec_from_file_location('cp', P)
cp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cp)

class ConstrainedPathTests(unittest.TestCase):
    def test_wrong_arm_hash_is_rejected(self):
        with self.assertRaises(ValueError): cp.validate_anchor(np.array([.18,.095,.095]))
    def test_centered_inversion(self):
        u=np.zeros((5,5,2)); u[1,2,0]=3
        self.assertEqual(cp.centered_inversion(u)[4,3,0],3)
    def test_normalization_and_missing_zero_mode(self):
        raw=np.array([3.,4.]); self.assertAlmostEqual(np.linalg.norm(cp.normalized_basis(raw)),1)
        with self.assertRaises(ValueError): cp.normalized_basis(np.zeros(2))
    def test_x_wave_rms(self):
        u=np.zeros((5,5,2)); u[1,0,0]=1
        self.assertAlmostEqual(cp.x_wave_rms(u),1/(25*np.sqrt(2)))
    def test_tampering_is_rejected(self):
        with self.assertRaises(ValueError): cp.verify_digest(b'bad','00')

    def test_repeated_baseline_step_is_rejected(self):
        base = np.zeros((45, 45, 48), dtype=np.float64)
        with self.assertRaises(ValueError): cp.validate_step_identity(base, base, 0.0)

    def test_wrong_shape_dtype_and_nan_are_rejected(self):
        with self.assertRaises(ValueError): cp.validate_field(np.zeros((45, 45, 47)))
        with self.assertRaises(ValueError): cp.validate_field(np.zeros((45, 45, 48), dtype=np.float32))
        bad = np.zeros((45, 45, 48), dtype=np.float64); bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError): cp.validate_field(bad)

    def test_fraction_targets_include_anchor_and_zero(self):
        self.assertEqual(cp.FRACTIONS, (1.0, .75, .5, .25, 0.0))

    def test_portable_paths_use_supplied_root(self):
        root = Path('synthetic-root')
        self.assertEqual(cp.canonical_paths(root)[0], root / 'Figure38-connection' / 'forward-45-8.npy')
        self.assertIn('Figure38-125/constrained_path', cp.canonical_paths(root)[1].as_posix())

if __name__ == '__main__': unittest.main()
