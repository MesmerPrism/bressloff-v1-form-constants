import json
import contextlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import bressloff_shift_increment as si


def test_symmetric_real_matrix_discards_only_roundoff_imaginary_part():
    matrix = [[1.0 + 1e-14j, 2.0], [2.0, 3.0 - 1e-14j]]
    actual, imag_max = si.symmetric_real_matrix(matrix, "m")
    assert np.allclose(actual, [[1.0, 2.0], [2.0, 3.0]])
    assert abs(imag_max - 1e-14) < 1e-25


def test_symmetric_real_matrix_rejects_material_imaginary_part():
    with contextlib.suppress(ValueError):
        si.symmetric_real_matrix([[1.0 + 1e-5j, 0.0], [0.0, 1.0]], "m")
        raise AssertionError("material imaginary part was accepted")


def test_remainder_encloses_nominal_in_psd_order():
    nominal = np.array([[2.0, 0.2], [0.2, 1.0]])
    lower = nominal - np.array([[0.1, 0.02], [0.02, 0.1]])
    upper = nominal + np.array([[0.1, 0.02], [0.02, 0.1]])
    check = si.check_matrix_enclosure(nominal, lower, upper, tolerance=1e-12)
    assert check["lower_psd"] and check["upper_psd"]
    assert check["entrywise_bound"]


def test_increment_uses_matrix_difference_not_minimum_difference():
    row = {
        "n": 243,
        "p": 729,
        "tau": 0.1,
        "schedule_error": 0.0,
        "high_radius": {"finite_radius": 100.0, "cutoff": 121},
        "rows": [
            {"name": "q0", "shift": [0.0, 0.0],
             "compressed": {"gram": [[2, 0], [0, 1]], "form": [[1, 0], [0, 2]],
                             "generalized_minimum": 1},
             "lifted": {"form_nominal": [[1, 0], [0, 2]],
                        "form_lower": [[.9, 0], [0, 1.9]],
                        "form_upper": [[1.1, 0], [0, 2.1]],
                        "generalized_minimum_nominal": 1,
                        "generalized_minimum_lower": .9,
                        "generalized_minimum_upper": 1.1}},
            {"name": "shift_source", "shift": [1.0, 0.0],
             "compressed": {"gram": [[2, 0], [0, 1]], "form": [[2, 0], [0, 4]],
                             "generalized_minimum": 2},
             "lifted": {"form_nominal": [[2, 0], [0, 4]],
                        "form_lower": [[1.9, 0], [0, 3.9]],
                        "form_upper": [[2.1, 0], [0, 4.1]],
                        "generalized_minimum_nominal": 2,
                        "generalized_minimum_lower": 1.9,
                        "generalized_minimum_upper": 2.1}},
        ],
    }
    result = si.analyse_row(row, shift_source=[1.0, 0.0])
    assert np.allclose(result["compressed_delta"], [[1, 0], [0, 2]])
    assert np.allclose(result["lifted_delta"], [[1, 0], [0, 2]])
    assert np.allclose(result["compressed_delta_generalized_eigenvalues"], [0.5, 2.0])
    assert result["whole_span_stiffens"]


def test_loader_rejects_wrong_translation_report():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bad.json"
        path.write_text(json.dumps({"format": "wrong", "rows": []}), encoding="utf-8")
        try:
            si.load_translation_report(path)
        except ValueError as exc:
            assert "format" in str(exc)
        else:
            raise AssertionError("wrong format was accepted")


def test_loader_rejects_missing_shift_trial():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "bad.json"
        path.write_text(json.dumps({"format": "bressloff-translation-form-v2",
                                    "rows": [{"n": 3, "rows": []}]}), encoding="utf-8")
        try:
            si.load_translation_report(path)
        except ValueError as exc:
            assert "q0" in str(exc)
        else:
            raise AssertionError("missing shift_source was accepted")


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
    print("shift-increment tests: 6 passed")
