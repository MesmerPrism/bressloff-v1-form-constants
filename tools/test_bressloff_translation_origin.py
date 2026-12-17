import importlib.util
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("translation_origin", HERE / "bressloff_translation_origin.py")
target = importlib.util.module_from_spec(spec)
spec.loader.exec_module(target)


class TranslationOriginTests(unittest.TestCase):
    def test_rejects_collinear_translations(self):
        field = np.zeros((5, 5, 3))
        field[:, :, 0] = np.cos(2 * np.pi * np.arange(5)[:, None] / 5)
        with self.assertRaisesRegex(ValueError, "independent"):
            target.fourier_translation_basis(field)

    def test_rejects_off_center_field(self):
        field = np.zeros((5, 5, 1))
        field[0, 1, 0] = 1.
        with self.assertRaisesRegex(ValueError, "imaginary"):
            target.fourier_translation_basis(field)

    def test_padded_forward_normalization_keeps_negative_and_positive_modes(self):
        planes = np.zeros((5, 5), complex)
        planes[1, -2] = planes[-1, 2] = .5
        a = target.pad_single_hat(planes, 15)
        x, y = np.indices(a.shape)
        np.testing.assert_allclose(np.fft.ifft2(a, norm="forward"),
                                   np.cos(2*np.pi*(x - 2*y)/15), atol=1e-14)

    def test_fourier_basis_uses_real_fft_and_signed_k_columns(self):
        grid = np.arange(5)
        xx, yy = np.meshgrid(grid, grid, indexing="ij")
        field = np.stack((np.cos(2 * np.pi * xx / 5) + np.cos(2 * np.pi * yy / 5),
                          np.cos(2 * np.pi * xx / 5) - 2 * np.cos(2 * np.pi * yy / 5)), axis=-1)
        basis, transform, spectrum = target.fourier_translation_basis(field)
        self.assertEqual(basis.shape, (50, 2))
        self.assertEqual(transform.shape, (2, 2))
        np.testing.assert_allclose(spectrum.imag, 0.0, atol=1e-12)
        np.testing.assert_allclose(basis.T @ basis, np.eye(2), atol=1e-12)
        k = np.array([0, 1, 2, -2, -1])
        columns = np.column_stack(((spectrum.real*k[:, None, None]).ravel(),
                                   (spectrum.real*k[None, :, None]).ravel()))
        np.testing.assert_allclose(basis @ transform, columns, atol=1e-12)

    def test_pair_basis_change_is_right_multiplication_by_inverse_R(self):
        pair = np.arange(12.0).reshape(6, 2)
        r = np.array([[2.0, 1.0], [0.0, 3.0]])
        np.testing.assert_allclose(target.transform_pair(pair, r), pair @ np.linalg.inv(r))

    def test_coefficient_space_k_is_not_pointwise_physical_multiplication(self):
        coeff = np.ones((4, 3))
        diagonal = np.arange(12.0).reshape(4, 3)
        local = np.eye(3)
        expected = diagonal * coeff + coeff @ local
        np.testing.assert_allclose(target.k_apply_hat(coeff, diagonal, local), expected)


if __name__ == "__main__":
    unittest.main()
