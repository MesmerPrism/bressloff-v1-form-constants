import os
import unittest
from types import SimpleNamespace

import numpy as np

import bressloff_angular_krylov as angular
import bressloff_angular_rate as rate
import bressloff_wider as wider
import bressloff_spatial_stream as stream
from bressloff_angular_rate import BIAS, MU, Q, SHIFT, ORDERS
from bressloff_spatial_stream import N495_ORDER, StreamedKrylov, memory_estimate


def even_field(n):
    rng = np.random.default_rng(124)
    value = 0.5 + rng.random((n, n, 96))
    reflected = np.roll(value[::-1, ::-1, :], (1, 1), axis=(0, 1))
    return (value + reflected) / 2.0


class SpatialStreamContract(unittest.TestCase):
    def setUp(self):
        os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        self.field = even_field(9)

    def test_shape_and_metadata_match_angular(self):
        reference = angular.AngularKrylov(self.field)
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        self.assertEqual(subject.shape, reference.shape)
        np.testing.assert_array_equal(subject.diagonal, reference.diagonal)
        np.testing.assert_allclose(subject.local, reference.local, rtol=0, atol=0)
        self.assertEqual(subject.mu, reference.mu)

    def test_multiply_matches_angular_for_nonsymmetric_trial(self):
        reference = angular.AngularKrylov(self.field)
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        value = np.random.default_rng(7).normal(size=subject.shape)
        expected = reference.multiply(value)
        actual = subject.multiply(value)
        self.assertTrue(actual.flags.c_contiguous)
        np.testing.assert_allclose(actual, expected, rtol=3e-13, atol=3e-13)

    def test_kernel_matches_streamed_operator_in_physical_coordinates(self):
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        value = np.random.default_rng(9).normal(size=subject.shape)
        full = np.zeros(self.field.shape)
        full[np.ix_(subject._ix % 9, subject._iy % 9, np.arange(96))] = value
        physical = np.fft.ifft2(full, axes=(0, 1), norm="forward")
        reference = rate.StreamedOperator(self.field, order=ORDERS.get(9, angular.ORDER))
        band = reference.slope_band(physical)
        image = reference.action_from_band(band, physical) + physical
        expected_full = np.fft.fft2(image, axes=(0, 1), norm="forward")
        weighted = band[np.ix_(subject._ix % 9, subject._iy % 9, np.arange(96))].real
        expected = expected_full[np.ix_(subject._ix % 9, subject._iy % 9, np.arange(96))].real
        np.testing.assert_allclose(subject.kernel(weighted), expected, rtol=5e-12, atol=5e-12)

    def test_kernel_is_mu_k_alone_on_slope_weighted_input(self):
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        value = np.random.default_rng(10).normal(size=subject.shape)
        direct = MU * (value @ subject.local + value * subject.diagonal)
        np.testing.assert_allclose(subject.kernel(value), direct, rtol=0, atol=0)
        self.assertGreater(float(np.std(subject.diagonal)), 0.0)

    def test_kernel_of_multiply_matches_angular_action_in_place(self):
        reference = angular.AngularKrylov(self.field)
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        value = np.random.default_rng(11).normal(size=subject.shape)
        expected = reference.action(value)
        weighted = subject.multiply(value)
        np.testing.assert_allclose(subject.kernel(weighted), expected, rtol=3e-13, atol=3e-13)
        weighted = value.copy()
        subject.multiply(weighted, out=weighted)
        subject.kernel(weighted, out=weighted)
        np.testing.assert_allclose(weighted, expected, rtol=3e-13, atol=3e-13)

    def test_kernel_supports_separate_and_true_in_place_output(self):
        reference = angular.AngularKrylov(self.field)
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        value = np.random.default_rng(8).normal(size=subject.shape)
        weighted = reference.multiply(value)
        expected = reference.action(value)
        separate = subject.kernel(weighted)
        self.assertTrue(separate.flags.c_contiguous)
        np.testing.assert_allclose(separate, expected, rtol=3e-13, atol=3e-13)
        returned = subject.kernel(weighted, out=weighted)
        self.assertIs(returned, weighted)
        self.assertTrue(weighted.flags.c_contiguous)
        np.testing.assert_allclose(weighted, expected, rtol=3e-13, atol=3e-13)

    def test_shifted_mapping_and_guard_rejection(self):
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        ix, iy = angular.sectors.indices(9, SHIFT[0]), angular.sectors.indices(9, SHIFT[1])
        self.assertEqual(subject._ix.tolist(), ix.tolist())
        self.assertEqual(subject._iy.tolist(), iy.tolist())
        calls = []

        def stop():
            calls.append(True)
            raise RuntimeError("stop")

        with self.assertRaisesRegex(RuntimeError, "stop"):
            StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=stop)
        self.assertTrue(calls)

    def test_rejects_bad_inversion_and_imaginary_slope(self):
        bad = self.field.copy()
        bad[1, 2, 0] += 1e-6
        with self.assertRaises(ArithmeticError):
            StreamedKrylov(bad, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)

    def test_n495_data_budget_is_below_750_mib(self):
        self.assertEqual(N495_ORDER, 4698)
        estimate = memory_estimate()
        self.assertGreater(estimate, 600 * 1024**2)
        self.assertLess(estimate, 750 * 1024**2)

    def test_partial_overlap_is_rejected(self):
        subject = StreamedKrylov(self.field, order=ORDERS.get(9, angular.ORDER), guard=lambda: None)
        base = np.empty((subject.shape[0] + 1, subject.shape[1], 96), dtype=np.float64)
        with self.assertRaises(ValueError):
            subject.multiply(base[:-1], out=base[1:])

    def test_wider_chunk_split_matches_unsplit_symbol(self):
        order = 8
        h = SimpleNamespace(m=96, c=dict(angle=120, critical_q=Q, scale=1., cells=1))
        nodes, weights = wider.c.roots_legendre(order)
        angles = nodes * np.pi / 3
        phi = np.pi * (np.arange(96)[:, None] / 96 + nodes / 3)
        co, si = np.cos(phi), np.sin(phi)
        periodic = np.concatenate((angles - np.pi, angles, angles + np.pi))
        ix = np.array([0])
        iy = np.arange(-2, 3)
        actual = stream._wider_chunk(h, ix, iy, SHIFT, order, nodes, weights,
                                     co, si, periodic)
        expected = wider.symbol(h, ix, iy, SHIFT, order)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
