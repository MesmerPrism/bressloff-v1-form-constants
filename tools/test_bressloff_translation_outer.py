import math
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bressloff_translation_outer as outer

import bressloff_translation_weighted as weighted

REPO = Path(weighted.__file__).resolve().parents[1] / "reports"
REPORTS = [REPO / name for name in (
    "bressloff-translation-weighted.json",
    "bressloff-translation-27.json",
    "bressloff-translation-33.json",
)]


def test_row_coefficients_retains_both_failure_branches():
    row = outer.row_coefficients(
        a=0.01, b=0.02, projected=-1e-13, linear_norm=0.0,
        k=0.004, e0=1e-15, e1=2e-14, w=1.8, tau=1e-22,
        l1=0.09, l2=1.7, l3=14.0, l4=110.0, t3=2e-16,
        e2=0.1, e3=0.2, weighted_e2=0.27, g=0.01,
        weyl_ordering=True,
    )
    assert row["status"] == "valid"
    assert row["positive_complement"] is True
    assert row["normalized_lower_coefficient"] < 0.0
    assert row["limit_branch"] == "schur_coefficient"

    failed = outer.row_coefficients(
        a=0.01, b=0.02, projected=0.0, linear_norm=0.0,
        k=0.004, e0=0.0, e1=0.0, w=0.0, tau=0.0,
        l1=1.0, l2=1.0, l3=1.0, l4=1.0, t3=0.0,
        e2=0.0, e3=0.0, weighted_e2=0.0, g=1e-6,
        weyl_ordering=True,
    )
    assert failed["status"] == "failed"
    assert failed["limit_branch"] == "positive_complement"


def test_bisection_rounds_down_and_keeps_true_margin():
    constants = dict(
        projected=-1e-13, linear_norm=0.0, k=0.004,
        e0=1e-15, e1=2e-14, w=1.8, tau=1e-22,
        l1=0.09, l2=1.7, l3=14.0, l4=110.0, t3=2e-16,
        e2=0.1, e3=0.2, weighted_e2=0.27, g=0.001,
        weyl_ordering=True,
    )
    result = outer.find_outer_endpoint(0.01, 0.05, constants, quantum=1e-6)
    assert result["endpoint"] <= result["raw_endpoint"]
    assert result["step"] == 1e-6
    assert outer.row_coefficients(0.01, result["endpoint"], **constants)["positive"] is True
    assert outer.row_coefficients(0.01, result["endpoint"] + result["step"], **constants)["positive"] is False


def test_corrupt_source_file_is_rejected_by_normalized_hash_gate():
    with tempfile.TemporaryDirectory() as tmp:
        corrupt = Path(tmp) / REPORTS[0].name
        corrupt.write_bytes(REPORTS[0].read_bytes() + b"\n")
        try:
            outer.validate_reports([corrupt, REPORTS[1], REPORTS[2]], quantum=1e-9)
        except ValueError as exc:
            assert "hash" in str(exc)
        else:
            raise AssertionError("corrupt source was accepted")


def test_nonpositive_or_coarse_quantum_is_rejected():
    for quantum in (0.0, -1e-9, 2e-3):
        try:
            outer.validate_reports(REPORTS, quantum=quantum)
        except ValueError as exc:
            assert "quantum" in str(exc)
        else:
            raise AssertionError("invalid quantum was accepted")


def test_mismatching_prior_row_is_rejected_before_reconstruction():
    report = json.loads(REPORTS[1].read_text(encoding="utf-8"))
    report["control"]["geometric_grid_rows"][0]["k"] += 1e-9
    try:
        outer.validate_report_data(report, expected_n=27, expected_format="bressloff-translation-weighted-27-v1")
    except ValueError as exc:
        assert "uniform" in str(exc) or "mismatch" in str(exc)
    else:
        raise AssertionError("mismatching prior row was accepted")


def test_applicability_metadata_separates_zero_coefficients_from_global_bounds():
    report = json.loads((Path(__file__).resolve().parents[1] / "reports" / "bressloff-translation-outer.json").read_text(encoding="utf-8"))
    rationale = report["extension_rationale"]
    assert rationale["l1_l2_scope"] == "Taylor coefficients evaluated at zero; not global bounds"
    assert rationale["l3_l4_scope"] == "global derivative bounds"
    assert "bressloff_translation_refinement.py" in rationale["l3_l4_source"]
    assert "bressloff_translation_refinement.py" in rationale["tau_source"]
    assert report["applicability_audit"]["uniform_gap_away_from_zero_assumed"] is False


def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(unittest.FunctionTestCase(test)
        for name, test in globals().items() if name.startswith("test_") and callable(test))
