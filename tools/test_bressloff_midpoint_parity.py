import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE = Path(__file__).with_name("bressloff_midpoint_parity.py")
SPEC = importlib.util.spec_from_file_location("parity", MODULE)
parity = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(parity)


class ParityTests(unittest.TestCase):
    def test_common_shift_uses_requested_sign_convention(self):
        shift = parity.common_shift_from_phases(0.7, -0.2)
        self.assertTrue(np.allclose(shift, (0.5, -0.7)))


    def test_wrong_sign_shift_is_detected_by_inversion_defect(self):
        n = 9
        y, x = np.indices((n, n))
        field = np.cos(2 * np.pi * x / n - 1.25) + 0.4 * np.cos(2 * np.pi * y / n + 0.75)
        good = parity.fourier_shift(field, (-0.75, 1.25))
        wrong = parity.fourier_shift(field, (0.75, -1.25))
        self.assertLess(parity.inversion_defect(good), 1e-12)
        self.assertGreater(parity.inversion_defect(wrong), 1e-3)


    def test_odd_perturbation_is_reported_as_odd_part(self):
        n = 8
        y, x = np.indices((n, n))
        even = np.cos(2 * np.pi * x / n)
        odd = 0.125 * np.sin(2 * np.pi * y / n)
        metrics = parity.parity_metrics(even + odd)
        self.assertGreater(metrics["odd_rms"], 0.0)
        self.assertGreater(metrics["odd_relative_l2"], 0.1)
        self.assertGreater(metrics["even_rms"], metrics["odd_rms"])


    def test_hash_control_rejects_wrong_binary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "field.npy"
            path.write_bytes(b"not-the-field")
            expected = hashlib.sha256(b"different").hexdigest()
            try:
                parity.verify_binary_hash(path, expected)
            except ValueError as exc:
                self.assertIn("hash mismatch", str(exc))
            else:
                raise AssertionError("wrong binary hash was accepted")

    def test_even_cosine_derivative_has_zero_even_leakage(self):
        n = 9
        y, x = np.indices((n, n))
        cosine = np.cos(2 * np.pi * x / n)
        derivative = np.fft.ifft2(
            1j * (np.fft.fftfreq(n) * n)[None, :] * np.fft.fft2(cosine, norm="forward"),
            norm="forward",
        ).real
        self.assertLess(parity.normalized_even_leakage(derivative), 1e-12)

    def test_sidecar_validation_rejects_wrong_wave_amplitude(self):
        metadata = {"gain": 0.1, "field_sha256": "ok", "metrics": {
            "amplitudes_complex": [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]}}
        try:
            parity.validate_sidecar(metadata, 0.1, "ok", np.array([1+0j, 0+0.9j, 1+0j]), 1e-13)
        except ValueError as exc:
            self.assertIn("amplitude", str(exc))
        else:
            raise AssertionError("wrong wave amplitude was accepted")

    def test_nine_sample_grid_has_five_nodes_and_four_half_steps(self):
        samples = parity.sample_parameters()
        self.assertEqual(len(samples), 9)
        self.assertEqual([row["kind"] for row in samples].count("node"), 5)
        self.assertEqual([row["kind"] for row in samples].count("half"), 4)


if __name__ == "__main__":
    unittest.main()
