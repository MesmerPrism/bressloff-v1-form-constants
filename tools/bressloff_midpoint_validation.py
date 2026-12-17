"""Read-only coordinator for the Figure 38 midpoint contraction diagnostics.

This module deliberately performs no production solve.  It imports the three
completed study helpers by their public bare names and records every interval,
including rejected intervals and coverage gaps.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

from bressloff_midpoint_even_path import gain_at, load_even_path, normalized_sha256
from bressloff_midpoint_interval import bound_response_slopes
from bressloff_midpoint_coercivity import schur_lower_test
from bressloff_midpoint_radius import evaluate_interval, max_angular_column
from bressloff_oversample import Padded


FORMAT = "bressloff-midpoint-validation-v1"
N, M = 45, 72
EXPECTED_DIMENSION = (N * N + 1) * M // 2
MAX_SECONDS = 420.0
MAX_RSS_MIB = 512.0
MIN_STARTUP_FREE_MIB = 5.5 * 1024.0
MIN_RUNTIME_FREE_MIB = 4.0 * 1024.0


def _pause(markers: tuple[Path, ...]) -> None:
    found = [str(p) for p in markers if p.exists()]
    if found:
        raise RuntimeError("PAUSE marker present: " + ", ".join(found))


def _memory() -> tuple[float, float]:
    from bressloff_midpoint_tube import available_memory_mib, rss_mib
    return available_memory_mib(), rss_mib()


def _guard(markers: tuple[Path, ...], started: float) -> None:
    _pause(markers)
    free, rss = _memory()
    if time.monotonic() - started > MAX_SECONDS:
        raise TimeoutError("maximum runtime exceeded")
    if free < MIN_RUNTIME_FREE_MIB:
        raise MemoryError(f"runtime free memory below 4 GiB: {free / 1024:.2f} GiB")
    if rss > MAX_RSS_MIB:
        raise MemoryError(f"process RSS exceeds 512 MiB: {rss:.1f} MiB")


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report is not an object: {path}")
    return value


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _finite(value: Any, label: str = "diagnostic") -> None:
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ValueError(f"non-finite {label}")
    if isinstance(value, dict):
        for key, child in value.items():
            _finite(child, f"{label}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _finite(child, f"{label}[{index}]")


def _metadata(even: dict[str, Any]) -> dict[str, Any]:
    required = ("format", "model_family", "source_key", "implementation_status",
                "public_claim_level", "rights_status", "parameters")
    for key in required:
        if key not in even:
            raise ValueError(f"even report missing metadata: {key}")
    if even["format"] != "bressloff-midpoint-even-path-v2":
        raise ValueError("unexpected even report format")
    params = even["parameters"]
    if params.get("n") != N or params.get("m") != M:
        raise ValueError("even report grid metadata is not 45x45x72")
    flags = {key: bool(even.get(key, False)) for key in (
        "calibration_claim_allowed", "stability_claim_allowed",
        "existence_claim_allowed", "connection_claim_allowed",
        "continuity_claim_allowed")}
    if any(flags.values()):
        raise ValueError("even report permits a claim this diagnostic cannot prove")
    return {"format": even["format"], "model_family": even["model_family"],
            "source_key": even["source_key"],
            "implementation_status": even["implementation_status"],
            "public_claim_level": even["public_claim_level"],
            "rights_status": even["rights_status"], **flags,
            "false_flags": even.get("false_flags", {})}


def validate(*, root: str | Path, segment_report: str, parity_report: str,
             even_report: str, pause: tuple[str, ...] = (), subdivisions: int = 8) -> dict[str, Any]:
    started = time.monotonic()
    root = Path(root).resolve()
    markers = tuple(Path(p) for p in pause) + tuple(root / f"Figure38-{i}" / "PAUSE"
                                                   for i in (123, 124, 125))
    _pause(markers)
    free, rss = _memory()
    if free < MIN_STARTUP_FREE_MIB:
        raise MemoryError(f"startup free memory below 5.5 GiB: {free / 1024:.2f} GiB")
    if subdivisions not in (4, 8, 16):
        raise ValueError("subdivisions must be 4, 8, or 16")
    seg = _resolve(root, segment_report)
    parity = _resolve(root, parity_report)
    even_path = _resolve(root, even_report)
    if normalized_sha256(even_path) != "1a88dc02a55dcdc36e7561f72e2c3a8fea9a2b9462f0ca8bfb478712e7cab49e":
        raise ValueError("unexpected path residual report digest")
    even = _json(even_path)
    metadata = _metadata(even)
    path = load_even_path(root, segment_report, parity_report, pause=tuple(str(p) for p in markers))
    if even.get("pinned_segment_report", {}).get("sha256") != normalized_sha256(seg):
        raise ValueError("even report is not bound to the supplied segment report")
    if even.get("authoritative_parity_report", {}).get("normalized_lf_sha256") != normalized_sha256(parity):
        raise ValueError("even report is not bound to the supplied parity report")
    coeffs = np.asarray(path["coefficients"], dtype=float)
    if coeffs.shape != (5, N, N, M) or not np.isfinite(coeffs).all():
        raise ValueError("quartic coefficients are not finite with shape (5,45,45,72)")
    if EXPECTED_DIMENSION != 72936:
        raise AssertionError("dimension formula changed")
    h = path["h"]
    eta = float(even["refined_bernstein_bound"]["max_bound"])
    maxcol = max_angular_column(h.local.tolist(), h.diag.tolist())
    intervals: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    width = 4.0 / subdivisions
    for index in range(subdivisions):
        _guard(markers, started)
        left, right = -2.0 + index * width, -2.0 + (index + 1) * width
        record: dict[str, Any] = {"index": index, "lo": left, "hi": right}
        try:
            a = Padded(h, 3 * h.n, gain_at(path, (left + right) / 2.0))
            smin, slope_upper, bound = bound_response_slopes(
                a, coeffs, left, right, pause=tuple(str(p) for p in markers),
                guard=lambda _label: _guard(markers, started))
            if not np.isfinite(slope_upper).all() or slope_upper.shape != (3 * N, 3 * N, M):
                raise ValueError("slope upper envelope is non-finite or has wrong shape")
            cap = 1.0 / (1.0 - float(h.bias) ** 2)
            upper_defect = max(0.0, float(np.max(slope_upper)) - cap)
            if upper_defect > 1e-9:
                raise ValueError("slope upper-bound defect exceeds tolerance")
            # The analytic scalar cap is the exact upper input to the Schur
            # test; retain the pre-clamp defect above as a diagnostic.
            slope_upper = np.minimum(slope_upper, cap)
            mu0 = float(h.c["critical_mu"] * (1.0 + gain_at(path, left)))
            mu1 = float(h.c["critical_mu"] * (1.0 + gain_at(path, right)))
            coercivity = schur_lower_test(
                a, slope_upper, cut=.010, tau_list=(.0003,),
                guard=lambda: _guard(markers, started), slope_upper=slope_upper,
                smin=smin, mu_lower=min(mu0, mu1), mu_upper=max(mu0, mu1),
                residual_steps=2, residual_alpha=.015)
            _finite(bound, "slope bound")
            _finite(coercivity, "coercivity")
            if coercivity.get("status") != "ok":
                raise ValueError("coercivity rejected: " + str(coercivity.get("reason", "unknown")))
            trial = coercivity.get("trials", [])[0]
            if coercivity.get("dimension") != EXPECTED_DIMENSION:
                raise ValueError("coercivity dimension mismatch")
            diagnostics = coercivity["diagnostics"]
            if coercivity["critical_dimension"] != 6 or diagnostics["residual_steps"] != 2:
                raise ValueError("unexpected critical dimension or correction count")
            defect = max(diagnostics["diagonalization_residual"], diagnostics["basis_orthogonality_error"],float(coercivity.get("inversion_defect", np.inf)),
                         float(coercivity.get("upper_bound_defect", np.inf)))
            if not np.isfinite(defect) or defect > 1e-10:
                raise ValueError("coercivity defect check failed")
            record.update({"status": "pass", "smin": float(smin), "slope_upper": float(np.max(slope_upper)),
                           "upper_bound_defect": upper_defect, "bound": bound,
                           "coercivity": {"dimension": coercivity["dimension"],
                                          "critical_dimension": coercivity["critical_dimension"],
                                          "mu_interval": coercivity["mu_interval"],
                                          "trial": trial, "diagnostics": diagnostics,
                                          "min_eig_A": trial["min_eig_A"],
                                          "upper_bound_defect": coercivity["upper_bound_defect"],
                                          "inversion_defect": coercivity["inversion_defect"]}})
            if trial.get("min_eig_A", -np.inf) > 1e-10:
                rows.append({"lo": left, "hi": right, "smin": float(smin), "tau": .0003,
                             "schur_margin": float(trial["min_eig_A"]), "eta": eta,
                             "min_eig_A": float(trial["min_eig_A"]), "upper_bound_defect": upper_defect,
                             "constants": {"mu_max": max(mu0, mu1), "N": N, "M": M,
                                           "maxcol": maxcol, "bias": float(h.bias)}})
            else:
                record["status"] = "excluded"
                record["selection"] = "excluded: min_eig_A <= 1e-10"
        except (ArithmeticError, FloatingPointError,
                TypeError, ValueError) as exc:
            record.update({"status": "unsuccessful", "reason": str(exc)})
        intervals.append(record)
    _guard(markers, started)
    radius = evaluate_interval(rows) if len(rows) == subdivisions else {
        "format": "bressloff-midpoint-radius-v1", "status": "not_run",
        "reason": "not all intervals passed selection gates", "passing_rows": len(rows),
        "required_rows": subdivisions}
    full_cover = len(rows) == subdivisions and all(r["status"] == "pass" for r in intervals)
    result: dict[str, Any] = {"format": FORMAT, "status": "pass" if full_cover and radius.get("status") == "pass" else "incomplete",
        **{k: v for k, v in metadata.items() if k not in ("format", "implementation_status")},
        "implementation_status": "conditional inverse and contraction estimates on the centered finite grid",
        "reproducible_cli": ("python tools/bressloff_midpoint_validation.py --root . "
                             "--segment-report reports/bressloff-midpoint-segment.json "
                             "--parity-report reports/bressloff-midpoint-parity.json "
                             "--even-report reports/bressloff-midpoint-even-path.json "
                             "--out reports/bressloff-midpoint-validation.json "
                             f"--subdivisions {subdivisions}"),
        "parameters": {"n": N, "m": M, "dimension": EXPECTED_DIMENSION,
        "interval": [-2.0, 2.0], "subdivisions": subdivisions, "tau": .0003, "cut": .010,
        "residual_steps": 2, "residual_alpha": .015, "eta": eta, "maxcol": maxcol,
        "threads": 1, "max_runtime_seconds": MAX_SECONDS, "max_rss_mib": MAX_RSS_MIB},
        "inputs": {"even_report_normalized_lf_sha256": normalized_sha256(even_path),
                   "segment_report_normalized_lf_sha256": normalized_sha256(seg),
                   "parity_report_normalized_lf_sha256": normalized_sha256(parity)},
        "intervals": intervals, "coverage": {"required": subdivisions, "passing": len(rows),
        "gaps": [[row["lo"], row["hi"]] for row in intervals if row["status"] != "pass"]},
        "radius": radius}
    if full_cover:
        result["global_contraction"] = radius.get("global")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--segment-report", required=True)
    parser.add_argument("--parity-report", required=True)
    parser.add_argument("--even-report", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--subdivisions", type=int, choices=(4, 8, 16), default=8)
    parser.add_argument("--pause", nargs="*", default=[])
    args = parser.parse_args(argv)
    try:
        result = validate(root=args.root, segment_report=args.segment_report,
                          parity_report=args.parity_report, even_report=args.even_report,
                          pause=tuple(args.pause), subdivisions=args.subdivisions)
    except Exception as exc:
        parser.error(str(exc))
    output = Path(args.out)
    if not output.is_absolute():
        output = Path.cwd() / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(result["status"], result["coverage"])
    return 0 if result["status"] in {"pass", "incomplete"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
