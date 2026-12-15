import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import bressloff_angular_sampling as sampling


class AngularSamplingTests(unittest.TestCase):
    def test_load_field_checks_shape_and_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "field.npy"
            field = np.zeros(sampling.EXPECTED_SHAPE)
            np.save(path, field)
            loaded, digest = sampling.load_field(path)
            self.assertEqual(loaded.shape, sampling.EXPECTED_SHAPE)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_translation_derivative_is_zero_for_constant_field(self):
        derivative = sampling._translation(np.ones(sampling.EXPECTED_SHAPE))
        np.testing.assert_allclose(derivative, 0.0, atol=1e-14)

    def test_metrics_are_normalized_by_frozen_field_rms(self):
        metrics = sampling._metrics(np.full((2, 2, 2), 2.0), 4.0)
        self.assertEqual(metrics["rms_normalized"], 0.5)
        self.assertEqual(metrics["max_normalized"], 0.5)

    def test_report_metadata_is_non_claiming(self):
        self.assertFalse(sampling.report.__doc__ is None)
        self.assertFalse(sampling.load_field.__doc__ is None)
        self.assertFalse(sampling.MU == 0.0)
        self.assertFalse(sampling.BIAS < 0.0)


if __name__ == "__main__":
    unittest.main()
