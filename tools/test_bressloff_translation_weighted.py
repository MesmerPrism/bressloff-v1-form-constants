import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bressloff_translation_weighted as weighted


def test_weighted_penalty_matches_requested_scaling():
    row = weighted.row_coefficients(
        a=0.001,
        b=0.002,
        projected=-0.01,
        linear_norm=0.2,
        k=0.3,
        e0=1.0e-6, e1=2.0e-6, e2=3.0e-2, e3=4.0e-2,
        weighted_e2=5.0e-2,
        l1=0.1, l2=0.2, l3=0.3, l4=0.4, w=0.5, g=0.9, tau=1.0e-8,
        t3=0.06, weyl_ordering=True,
    )
    v = math.sqrt(1.0 + (0.002 * 0.5) ** 2)
    delta = 1.0e-8 + 0.002 * 0.1 + 0.002**2 * 0.2 / 2 + 0.002**3 * 0.3 / 6
    assert row["complement_lower"] == 0.9 - delta
    old_e = 1.0e-6 / 0.001 + 2.0e-6 + 0.002 * 0.03 + 0.002**2 * (0.2 * 0.5 / 2 + 0.3 * v / 6) + 1.0e-8 * v / 0.001
    assert math.isclose(row["old_E_over_r_upper"], old_e, rel_tol=1e-14)
    remainder = 1.0e-6 / 0.001 + 2.0e-6 + 0.002**2 * 0.04 + 0.002**3 * (0.3 * 0.5 / 6 + 0.4 * v / 24) + 1.0e-8 * v / 0.001
    expected = (0.002 * 0.05 + remainder / math.sqrt(0.9)) ** 2 / (1.0 - delta / 0.9)
    assert math.isclose(row["weighted_schur_penalty"], expected, rel_tol=1e-14)


def test_t3_formula_uses_ordered_random_symmetric_matrices_without_parity():
    import numpy as np

    rng = np.random.default_rng(38123)
    u = np.linalg.qr(rng.normal(size=(6, 2)))[0]
    wi, wj = rng.normal(size=(6, 2)), rng.normal(size=(6, 2))
    def symmetric():
        matrix = rng.normal(size=(6, 6))
        return (matrix + matrix.T) / 2.0
    h3, h2, h1 = symmetric(), symmetric(), symmetric()
    got = weighted.ordered_t3(u, wi, wj, h3 @ u, h2 @ u, h1 @ wj)
    x = wi.T @ h2 @ u
    expected = u.T @ h3 @ u / 6.0 - (x + x.T) / 2.0 + wi.T @ h1 @ wj
    assert np.allclose(got, expected)


def test_failed_complement_returns_null_coefficients():
    row = weighted.row_coefficients(
        1e-3, 1e-2, projected=0., linear_norm=0., k=0., e0=0., e1=0., w=0., tau=0.,
        l1=1., l2=1., l3=1., l4=1., t3=0., e2=0., e3=0., weighted_e2=0., g=1e-6,
        weyl_ordering=True)
    assert row["status"] == "failed"
    assert row["positive"] is None
    assert row["normalized_lower_coefficient"] is None

def test_finite_difference_rejects_an_incorrect_third_derivative():
    import numpy as np
    from types import SimpleNamespace
    # The second derivative is constant, so a nonzero third tensor is wrong.
    ref = SimpleNamespace(MU=1., diagonal_derivatives=lambda shift: (
        None, np.zeros((1, 1, 2, 2))))
    op = SimpleNamespace(size=1, m=1, S=lambda z: z)
    try:
        weighted._check_finite_difference(ref, op, np.ones((1, 1)),
            np.zeros((2, 2, 1, 1)), np.ones((2, 2, 2, 1, 1)))
    except ArithmeticError:
        return
    raise AssertionError("an inconsistent third derivative passed")


def test_status_names_the_grid_actually_analyzed():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "weighted"
        for n in (21, 27):
            weighted._finish_status(work, n, 96)
            assert f"N{n}/M96" in (work / "status.txt").read_text(encoding="utf-8")


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(test)
        for name, test in globals().items() if name.startswith("test_") and callable(test))
