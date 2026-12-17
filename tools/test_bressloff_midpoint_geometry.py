import unittest
from unittest import mock
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

import bressloff_midpoint_geometry as geometry


class GeometryTests(unittest.TestCase):
    def test_translation_and_amplitude_gauge(self):
        x = np.arange(12)[:, None, None]
        y = np.arange(12)[None, :, None]
        theta = np.arange(4)[None, None, :]
        template = np.sin(2 * np.pi * x / 12) + .4 * np.cos(2 * np.pi * y / 12) + .1 * theta
        shifted = geometry._fft_shift(template * 2.75, (0.37, -3.23))
        aligned, shift, check = geometry.align_to_template(shifted, template)
        self.assertLess(np.linalg.norm(aligned / 2.75 - template) / np.linalg.norm(template), 1e-8)
        self.assertEqual(check["method"], "orthonormal_fft_phase_gradient_newton")
        self.assertLess(check["gradient_norm"], 1e-10)
        self.assertAlmostEqual(shift[0], 0.37, places=8)
        self.assertAlmostEqual(shift[1], -3.23, places=8)

    def test_reversed_phase_sign_is_rejected(self):
        x = np.arange(12)[:, None, None]
        y = np.arange(12)[None, :, None]
        template = np.sin(2 * np.pi * x / 12) + .4 * np.cos(2 * np.pi * y / 12)
        shifted = geometry._fft_shift(template, (1.7, -2.4))
        aligned, shift, _ = geometry.align_to_template(shifted, template)
        self.assertAlmostEqual(shift[0], 1.7, places=8)
        self.assertAlmostEqual(shift[1], -2.4, places=8)
        self.assertLess(np.linalg.norm(aligned - template) / np.linalg.norm(template), 1e-8)

    def test_false_positive_shape_change_survives_scalar_gauge(self):
        base = np.zeros((12, 12, 4), dtype=float)
        base[2:5, 3:7, :] = 1.0
        altered = base.copy()
        altered[7:9, 8:10, :] = .5
        gauge = geometry.remove_scalar_growth(altered, base)
        self.assertGreater(np.linalg.norm(gauge), 0.1)

    def test_tangent_gauge_removes_translation_component(self):
        x = np.arange(12)[:, None, None]
        template = np.sin(2 * np.pi * x / 12) * np.ones((1, 12, 4))
        tangent = geometry._spatial_tangent(template, 0)
        projected, info = geometry.project_translation_gauge(tangent, template)
        self.assertLess(np.linalg.norm(projected), 1e-10)
        self.assertGreater(info["translation_projection_norm"], 1.0)

    def test_memory_gate_is_mocked_not_allocated(self):
        with mock.patch.object(geometry, "available_memory_mib", return_value=3599.0):
            with self.assertRaises(MemoryError):
                geometry.memory_guard(3600.0, "test")
        with mock.patch.object(geometry, "available_memory_mib", return_value=3072.0):
            self.assertEqual(geometry.memory_guard(3072.0, "test"), 3072.0)

    def test_lf_normalized_report_digest_accepts_crlf(self):
        with TemporaryDirectory() as directory:
            lf = Path(directory) / "lf.json"
            crlf = Path(directory) / "crlf.json"
            lf.write_bytes(b'{"format":"test"}\n{"row":1}\n')
            crlf.write_bytes(lf.read_bytes().replace(b"\n", b"\r\n"))
            self.assertEqual(geometry.sha256_lf_normalized(lf), geometry.sha256_lf_normalized(crlf))
            crlf.write_bytes(b'{"format":"changed"}\r\n{"row":1}\r\n')
            self.assertNotEqual(geometry.sha256_lf_normalized(lf), geometry.sha256_lf_normalized(crlf))


if __name__ == "__main__":
    unittest.main()
