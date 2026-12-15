import unittest

import numpy as np

import bressloff_translation_form as tf


def test_complex_parseval_and_integer_fft_lift_projection():
    n, p, m = 9, 27, 3
    rng = np.random.default_rng(4)
    u = rng.normal(size=(n, n, m))
    lifted = tf.lift(u, p)
    assert np.max(np.abs(tf.project(lifted, n) - u)) < 2e-12
    x = rng.normal(size=u.shape) + 1j * rng.normal(size=u.shape)
    lhs = tf.inner(x, x)
    rhs = np.sum(np.abs(np.fft.fft2(x, axes=(0, 1), norm="forward")) ** 2) / m
    assert abs(lhs - rhs) < 2e-12
    assert np.array_equal(tf.integer_frequencies(n), np.rint(np.fft.fftfreq(n) * n))


def test_pointwise_quadratic_matches_dense_complex_inverse():
    rng = np.random.default_rng(8)
    slope = np.array([[1.2, 1.7], [2.4, 3.1], [1.4, 1.8], [2.1, 2.7]])
    local = np.array([[.3, .04], [.04, .7]])
    w = rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2))
    mu = .91
    value, cross, direct = tf.pointwise_quadratic(w, slope, local, mu)
    h = np.zeros((8, 8))
    for i in range(4):
        h[2*i:2*i+2, 2*i:2*i+2] = np.diag(1 / slope[i]) - mu * local
    dense = np.vdot(w.ravel(), mu * np.linalg.solve(h, w.ravel()))
    assert abs(value - dense.real / w.size) < 2e-12
    assert abs(cross - 2 * value) < 2e-12
    assert abs(direct - value) < 2e-12


def test_generalized_form_is_hermitian_and_stride_one():
    rng = np.random.default_rng(12)
    t = rng.normal(size=(5, 5, 2, 2)) + 1j * rng.normal(size=(5, 5, 2, 2))
    z = 1.7 * t
    gram, q = tf.form_matrices(t, z, z, .8)
    assert np.max(np.abs(gram - gram.conj().T)) < 2e-12
    assert np.max(np.abs(q - q.conj().T)) < 2e-12
    assert np.isfinite(tf.generalized_minimum(gram, q))


def test_current_shift_is_verbatim_wider_coordinate():
    expected = [0.009003755154396532, 0.004017676080134898]
    assert tf.SHIFT_SOURCE.tolist() == expected
    assert tf.SHIFT_SOURCE.copy().tolist() == expected


def test_row_json_validation_rejects_bad_hash_without_field_work():
    try:
        tf._validate_row({"n": 243, "source_sha256": "bad"})
    except ValueError as exc:
        assert "SHA" in str(exc)
    else:
        raise AssertionError("bad row hash was accepted")


def test_generalized_minimum_uses_hermitian_congruence():
    gram = np.array([[2.0, .3], [.3, 1.0]])
    form = np.array([[1.0, .2], [.2, 3.0]])
    expected = np.linalg.eigvalsh(form, gram) if False else None
    # Explicitly form the symmetric G^{-1/2} A G^{-1/2} reference.
    values, vectors = np.linalg.eigh(gram)
    root = (vectors / np.sqrt(values)) @ vectors.T
    expected = np.linalg.eigvalsh(root @ form @ root).min()
    assert abs(tf.generalized_minimum(gram, form) - expected) < 1e-12


def test_stream_lift_is_real_and_matches_reference():
    rng = np.random.default_rng(22)
    u = rng.normal(size=(7, 7, 5))
    streamed = tf.stream_lift_real(u, 21, chunk=2)
    assert streamed.dtype == np.float64
    assert np.max(np.abs(streamed - tf.lift(u, 21).real)) < 2e-12


def test_signed_complex_action_matches_explicit_fourier_product():
    rng = np.random.default_rng(23)
    z = rng.normal(size=(9, 9, 2))
    diagonal = rng.normal(size=(9, 9, 2)) + 1j * rng.normal(size=(9, 9, 2))
    expected = np.fft.ifft2(np.fft.fft2(z, axes=(0, 1), norm="forward") * diagonal,
                            axes=(0, 1), norm="forward")
    actual = tf.apply_diagonal(z, diagonal)
    assert np.max(np.abs(actual - expected)) < 2e-12


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            suite.addTest(unittest.FunctionTestCase(function))
    return suite


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function()
    print("translation-form tests: 8 passed")
