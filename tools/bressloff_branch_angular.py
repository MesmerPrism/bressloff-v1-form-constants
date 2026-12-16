"""Bounded angular-resolution check of the Figure 38 low-gain branch approach."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

import bressloff_connection as connection
import bressloff_hexagon as hexagon
import bressloff_odd_compare as odd_compare
import bressloff_orbit_bounds as orbit_bounds
from bressloff_angular_defect import axial_interpolate
from bressloff_emergence import build, critical, star, wave
from bressloff_oversample import Padded, independent_rhs
from bressloff_exchange import coefficients

GAINS = (0.01030, 0.01032, 0.01034)
GRIDS = (37, 45)
ORIENTATIONS = (48, 60, 72)
SEED_REPORT = Path("reports/bressloff-branch-minimum.json")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def descriptor(path, shape):
    return {"path": path.name, "sha256": sha256(path), "shape": list(shape)}


def write_status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def check_pause(marker):
    if marker is not None and Path(marker).exists():
        raise RuntimeError("pause marker present; refusing to launch or continue")


def angular_hexagon(n, m, q_override=None, critical_mu_override=None):
    """Construct the finite-kernel Hexagon for any even M divisible by 3.

    The stock setup guard is intentionally stricter (M % 24) for older studies;
    this guarded constructor retains the same critical calculation and operators
    while allowing the requested M60/M72 comparison.
    """
    if n % 2 == 0 or m < 48 or m % 2 or m % 3:
        raise ValueError("n must be odd and M must be even, divisible by 3, and >=48")
    q, onset = critical("even", m, "finite")
    if q_override is not None:
        q = float(q_override)
    if critical_mu_override is not None:
        onset = float(critical_mu_override)
    c = {"kind": "even", "angle": 120, "n": n, "m": m, "cells": 1,
         "bias": 0.01, "scale": 1.0, "kernel": "finite",
         "critical_q": q, "critical_mu": onset}
    h = hexagon.Hexagon.__new__(hexagon.Hexagon)
    h.c, h.n, h.m, h.bias = c, n, m, 0.01
    # One build supplies both the local matrix and the rfft lateral diagonal.
    # Do not reconstruct either array separately: this keeps M60 on exactly
    # the same operator path as the stock M48/M72 constructor.
    h.local, h.diag = build(c)
    coeff = coefficients("even", m, "finite", q=q)
    h.a = coeff["self_constant"] + 0.01**2 * coeff["self_bias_squared"]
    h.d = coeff["gap_constant"] + 0.01**2 * coeff["gap_bias_squared"]
    h.eta = 0.01 * coeff["eta_per_bias"]
    h.total = 3 * h.a + 2 * h.d
    x, y = 2 * np.pi * np.indices((n, n)) / n
    waves = [np.exp(1j * (i * x + j * y))[:, :, None] * v * np.sqrt(m)
             for i, j, v, _ in star(c)]
    h.waves = np.array(waves).reshape(3, -1)
    h.mode = 2 * sum(waves).real
    return h


def checked_seed(path, expected_shape, expected_hash):
    if not path.exists():
        raise FileNotFoundError(path)
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise ValueError(f"seed hash mismatch before load: {path}")
    field = np.load(path, allow_pickle=False)
    if field.shape != expected_shape or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid seed {path}: {field.shape} {field.dtype}")
    return field


def seed_reference(seed_report, seed_dir, n, gain, side):
    """Resolve and verify the exact 1.18 descriptor before reading its array."""
    data = json.loads(Path(seed_report).read_text(encoding="utf-8"))
    row = next((r for r in data["refinement"]["rows"]
                if r["gain"] == gain), None)
    if row is None:
        raise ValueError(f"gain missing from seed report: {gain}")
    field = row[f"n{n}"]["fields"][side]
    path = Path(seed_dir) / field["path"]
    if field["shape"] != [n, n, 48] or len(field["sha256"]) != 64:
        raise ValueError(f"invalid seed descriptor for {n} {gain} {side}")
    checked_seed(path, tuple(field["shape"]), field["sha256"])
    return {"path": path.name, "sha256": field["sha256"], "shape": field["shape"]}


def saved_path(out_dir, side, gain, n, m):
    label = f"gain_{gain:.5f}".replace(".", "_")
    matches = list(Path(out_dir).glob(f"{side}-*{label}-n{n}-m{m}.npy"))
    if len(matches) != 1:
        raise ValueError(f"expected one saved {side} field for {gain} N{n} M{m}, found {len(matches)}")
    return matches[0]


def checked_saved_field(path, shape):
    field = np.load(path, allow_pickle=False)
    if field.shape != tuple(shape) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid saved field: {path}")
    return field


def metrics(h, field, gain):
    amps = odd_compare.amplitudes(h, field)
    a3, a5 = Padded(h, 3 * h.n, gain), Padded(h, 5 * h.n, gain)
    return {
        "amplitudes_complex": [[float(v.real), float(v.imag)] for v in amps],
        "amplitude_magnitudes": [float(abs(v)) for v in amps],
        "product_phase": float(np.angle(np.prod(amps))),
        "product_magnitude": float(abs(np.prod(amps))),
        "residual_3n": float(np.max(abs(a3.rhs(field)))),
        "residual_5n": float(np.max(abs(a5.rhs(field)))),
        "independent_residual_3n": float(np.max(abs(independent_rhs(a3, field)))),
        "independent_residual_5n": float(np.max(abs(independent_rhs(a5, field)))),
        "rms": float(np.sqrt(np.mean(field * field))),
    }


def branch_guards(positive, switched):
    positive_mags = positive["amplitude_magnitudes"]
    switched_mags = switched["amplitude_magnitudes"]
    return {
        "positive_nonzero_triad": min(positive_mags) > 1e-8,
        "switched_nonzero_triad": min(switched_mags) > 1e-8,
        "positive_unequal_amplitudes": max(positive_mags) / min(positive_mags) > 1.2,
        "switched_unequal_amplitudes": max(switched_mags) / min(switched_mags) > 1.2,
        "positive_phase_near_zero": abs(positive["product_phase"]) < 1e-8,
        "switched_phase_gap": abs(switched["product_phase"]) > 0.1,
        "switched_phase_distinct_from_positive": abs(switched["product_phase"] - positive["product_phase"]) > 0.1,
    }


def solve_one(n, m, gain, positive_seed, switched_seed, h=None):
    h = angular_hexagon(n, m) if h is None else h
    positive = connection.Corrector(h).correct(axial_interpolate(positive_seed, m), gain)
    switched_result = odd_compare.fixed_gain_correct(
        h, axial_interpolate(switched_seed, m), gain)
    if switched_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"switched corrector unresolved: N{n} M{m} {gain}")
    switched = switched_result["field"]
    positive_metrics = metrics(h, positive, gain)
    switched_metrics = metrics(h, switched, gain)
    guards = branch_guards(positive_metrics, switched_metrics)
    if not all(guards.values()):
        raise ArithmeticError(f"branch identity guard failed: {guards}")
    worst = max(positive_metrics["residual_3n"], positive_metrics["residual_5n"],
                positive_metrics["independent_residual_3n"], positive_metrics["independent_residual_5n"],
                switched_metrics["residual_3n"], switched_metrics["residual_5n"],
                switched_metrics["independent_residual_3n"], switched_metrics["independent_residual_5n"])
    if not np.isfinite(worst) or worst > 2e-8:
        raise ArithmeticError(f"residual guard failed: {worst}")
    distance = orbit_bounds.distances(positive, switched, grid=128, depth=8)
    return positive, switched, {"positive": positive_metrics, "switched": switched_metrics,
                                "guards": guards,
                                "mu": float(h.c["critical_mu"] * (1. + gain)),
                                "distance": distance}


def stock_agreement(n, m):
    """Compare the guarded constructor to stock where stock accepts M."""
    if m not in (48, 72):
        return {"checked": False, "reason": "stock setup guard excludes M60"}
    guarded = angular_hexagon(n, m)
    stock = hexagon.Hexagon("even", n, m)
    checks = {
        "critical_q": bool(np.isclose(guarded.c["critical_q"], stock.c["critical_q"], rtol=0., atol=1e-13)),
        "critical_mu": bool(np.isclose(guarded.c["critical_mu"], stock.c["critical_mu"], rtol=0., atol=1e-13)),
        "local": bool(np.allclose(guarded.local, stock.local, rtol=0., atol=1e-13)),
        "diag": bool(np.allclose(guarded.diag, stock.diag, rtol=0., atol=1e-13)),
        "waves": bool(np.allclose(guarded.waves, stock.waves, rtol=0., atol=1e-13)),
    }
    if not all(checks.values()):
        raise ArithmeticError(f"stock agreement failed for M{m}: {checks}")
    return {"checked": True, "matches": checks}


def disjointness(rows):
    result = []
    for n in GRIDS:
        for m in ORIENTATIONS:
            at = {(r["gain"]): r["distance"] for r in rows if r["n"] == n and r["m"] == m}
            center = at[0.01032]
            lower = at[0.01030]
            upper = at[0.01034]
            result.append({"n": n, "m": m,
                           "center_interval": [center["lower"], center["upper"]],
                           "lower_flank_interval": [lower["lower"], lower["upper"]],
                           "upper_flank_interval": [upper["lower"], upper["upper"]],
                           "center_disjoint_from_lower_flank": center["upper"] < lower["lower"],
                           "center_disjoint_from_upper_flank": center["upper"] < upper["lower"]})
    return result


def assemble_report(rows, stock_checks, fixed_rows=None, source="saved-output verification"):
    disjoint = disjointness(rows)
    report = {"format": "bressloff-branch-angular-v2", "model_family": "bressloff_orientation_hypercolumn",
            "source_key": "bressloff-2001", "implementation_status": source,
            "public_claim_level": "finite sampled diagnostic; no connection claim",
            "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
            "bias": 0.01, "kernel": "finite", "gains": list(GAINS), "spatial_grids": list(GRIDS),
            "orientations": list(ORIENTATIONS),
            "nyquist_interpolation": "real periodic FFT with split source Nyquist coefficient",
            "absolute_gain": "mu = critical_mu * (1 + excess); row.mu is the value used by the corrector",
            "seed_report": "reports/bressloff-branch-minimum.json",
            "seed_hashes_verified_before_load": True,
            "stock_constructor_agreement": stock_checks,
            "rows": rows, "disjointness": disjoint,
            "all_six_resolutions_disjoint": all(x["center_disjoint_from_lower_flank"] and
                                                 x["center_disjoint_from_upper_flank"] for x in disjoint),
            "limits": ["Only three equal-gain samples and M48/M60/M72 are tested.",
                       "Orbit distances are finite translation/symmetry brackets; persistence of a shallow approach is not a branch connection.",
                       "No continuum, global stability, or historical identification claim is made."],
            "reproducible_cli": "python tools/bressloff_branch_angular.py"}
    if fixed_rows is not None:
        report["fixed_parameters"] = fixed_parameters_metadata(fixed_rows)
    return report


def varying_row(gain, n, m, h, seeds, fields, detail, saved_output_verification):
    return {"gain": gain, "n": n, "m": m,
            "critical_q": float(h.c["critical_q"]),
            "critical_mu": float(h.c["critical_mu"]),
            "mu": float(detail["mu"]), "seed_hashes": seeds, "fields": fields,
            "positive": detail["positive"], "switched": detail["switched"],
            "guards": detail["guards"], "distance": detail["distance"],
            "saved_output_verification": saved_output_verification}


def verify_saved(args):
    check_pause(args.pause_marker)
    rows = []
    stock_checks = {str(m): stock_agreement(37, m) for m in ORIENTATIONS if m in (48, 72)}
    for gain in GAINS:
        for n in GRIDS:
            seeds = {side: seed_reference(args.seed_report, args.seed_dir, n, gain, side)
                     for side in ("positive", "switched")}
            for m in ORIENTATIONS:
                check_pause(args.pause_marker)
                h = angular_hexagon(n, m)
                fields, field_desc = {}, {}
                for side in ("positive", "switched"):
                    path = saved_path(args.out_dir, side, gain, n, m)
                    field = checked_saved_field(path, (n, n, m))
                    fields[side] = field
                    field_desc[side] = descriptor(path, field.shape)
                pm, sm = metrics(h, fields["positive"], gain), metrics(h, fields["switched"], gain)
                guards = branch_guards(pm, sm)
                if not all(guards.values()):
                    raise ArithmeticError(f"saved branch identity guard failed: {n} M{m} {gain}")
                distance = orbit_bounds.distances(fields["positive"], fields["switched"], grid=128, depth=8)
                rows.append(varying_row(
                    gain, n, m, h, seeds, field_desc,
                    {"positive": pm, "switched": sm, "guards": guards,
                     "mu": float(h.c["critical_mu"] * (1. + gain)),
                     "distance": distance}, True))
    fixed_rows = verify_fixed_saved(args, rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = assemble_report(rows, stock_checks, fixed_rows=fixed_rows)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(args.status, phase="verification_complete", pid=os.getpid(), iterations=len(rows), results="saved_outputs_only")
    return report


def fixed_output_path(out_dir, side, gain):
    label = f"gain_{gain:.5f}".replace(".", "_")
    path = Path(out_dir) / f"fixed-{side}-{label}-n45-m72-qm48.npy"
    return path


def fixed_source_rows(report):
    return {float(row["gain"]): row for row in report["rows"]
            if row["n"] == 45 and row["m"] == 48}


def fixed_parameters_metadata(rows):
    return {"matched": ["N45 M48 seed fields", "M48 critical q", "M48 absolute mu",
                          "M72 response/operator evaluation at fixed q and mu"],
            "q_variation_controlled": True, "absolute_mu_variation_controlled": True,
            "rows": rows,
            "limits": ["This is three fixed-parameter controls, not a new continuation.",
                       "Only saved M48 seeds and the new M72 control fields are compared.",
                       "No historical or branch-connection claim follows."],
            "reproducible_cli": "python tools/bressloff_branch_angular.py"}


def verify_fixed_saved(args, varying_rows):
    source_rows = fixed_source_rows({"rows": varying_rows})
    verified = []
    for gain in GAINS:
        base = source_rows[gain]
        q = float(base["critical_q"])
        absolute_mu = float(base["mu"])
        h = angular_hexagon(45, 72, q_override=q,
                            critical_mu_override=absolute_mu / (1. + gain))
        if not (np.isclose(h.c["critical_q"], q, rtol=0., atol=1e-14) and
                np.isclose(h.c["critical_mu"] * (1. + gain), absolute_mu, rtol=0., atol=1e-14)):
            raise ArithmeticError("fixed parameter convention mismatch")
        fields, descriptors = {}, {}
        for side in ("positive", "switched"):
            path = fixed_output_path(args.out_dir, side, gain)
            field = checked_saved_field(path, (45, 45, 72))
            fields[side] = field
            descriptors[side] = descriptor(path, field.shape)
        pm, sm = metrics(h, fields["positive"], gain), metrics(h, fields["switched"], gain)
        guards = branch_guards(pm, sm)
        if not all(guards.values()):
            raise ArithmeticError(f"fixed saved branch guard failed at {gain}")
        distance = orbit_bounds.distances(fields["positive"], fields["switched"], grid=128, depth=8)
        verified.append({"gain": gain, "n": 45, "m": 72,
                         "fixed_q": q, "fixed_absolute_mu": absolute_mu,
                         "corrector_effective_critical_mu": float(h.c["critical_mu"]),
                         "corrector_mu_check": float(h.c["critical_mu"] * (1. + gain)),
                         "seed_hashes": {side: seed_reference(args.seed_report, args.seed_dir, 45, gain, side)
                                         for side in ("positive", "switched")},
                         "fields": descriptors, "positive": pm, "switched": sm,
                         "guards": guards, "distance": distance,
                         "mu": absolute_mu,
                         "saved_output_verification": True,
                         "comparison_to_n45_m48": {
                             "positive_phase_delta": float(pm["product_phase"] - base["positive"]["product_phase"]),
                             "switched_phase_delta": float(sm["product_phase"] - base["switched"]["product_phase"]),
                             "positive_amplitude_delta": [float(a - b) for a, b in zip(pm["amplitude_magnitudes"], base["positive"]["amplitude_magnitudes"])],
                             "switched_amplitude_delta": [float(a - b) for a, b in zip(sm["amplitude_magnitudes"], base["switched"]["amplitude_magnitudes"])],
                             "distance_interval_delta": [float(distance["lower"] - base["distance"]["lower"]),
                                                          float(distance["upper"] - base["distance"]["upper"])]}})
    return verified


def make_fixed_rows(args, source_rows, started):
    fixed_rows = []
    for gain in GAINS:
        check_pause(args.pause_marker)
        if time.monotonic() - started > args.max_seconds:
            raise TimeoutError("bounded run limit reached before next fixed control")
        base = source_rows[gain]
        q, absolute_mu = float(base["critical_q"]), float(base["mu"])
        h = angular_hexagon(45, 72, q_override=q,
                            critical_mu_override=absolute_mu / (1. + gain))
        seeds = {side: checked_seed(args.seed_dir / base["seed_hashes"][side]["path"],
                                    (45, 45, 48), base["seed_hashes"][side]["sha256"])
                 for side in ("positive", "switched")}
        positive, switched, detail = solve_one(45, 72, gain, seeds["positive"],
                                               seeds["switched"], h=h)
        paths = {"positive": fixed_output_path(args.out_dir, "positive", gain),
                 "switched": fixed_output_path(args.out_dir, "switched", gain)}
        for side, field in (("positive", positive), ("switched", switched)):
            np.save(paths[side], field, allow_pickle=False)
        fixed_rows.append({"gain": gain, "n": 45, "m": 72,
                           "fixed_q": q, "fixed_absolute_mu": absolute_mu,
                           "corrector_effective_critical_mu": float(h.c["critical_mu"]),
                           "corrector_mu_check": float(h.c["critical_mu"] * (1. + gain)),
                           "mu": absolute_mu,
                           "seed_hashes": {side: base["seed_hashes"][side]
                                           for side in ("positive", "switched")},
                           "fields": {side: descriptor(paths[side], field.shape)
                                      for side, field in (("positive", positive),
                                                          ("switched", switched))},
                           "source_n45_m48": {"critical_q": q, "absolute_mu": absolute_mu},
                           **detail, "saved_output_verification": False})
        write_status(args.status, phase="fixed_control_running", pid=os.getpid(),
                     iterations=len(fixed_rows), results=f"N45 M72 fixed-q gain={gain:.5f}")
    return fixed_rows


def fixed_control(args):
    check_pause(args.pause_marker)
    if any(fixed_output_path(args.out_dir, side, gain).exists()
           for side in ("positive", "switched") for gain in GAINS):
        raise RuntimeError("fixed-control output detected; refusing duplicate solves")
    base_report = json.loads(args.report.read_text(encoding="utf-8"))
    if len(base_report.get("rows", [])) != 18 or "fixed_parameters" in base_report:
        raise RuntimeError("expected existing 18-row report without fixed control")
    source_rows = fixed_source_rows(base_report)
    started = time.monotonic()
    write_status(args.status, phase="fixed_control_starting", pid=os.getpid(), iterations=0, results="none")
    fixed_rows = make_fixed_rows(args, source_rows, started)
    base_report["fixed_parameters"] = fixed_parameters_metadata(fixed_rows)
    args.report.write_text(json.dumps(base_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(args.status, phase="fixed_control_complete", pid=os.getpid(), iterations=3,
                 results="fixed_parameters_written")
    return base_report


def run(args):
    check_pause(args.pause_marker)
    if args.report.exists() or any(args.out_dir.glob("*.npy")):
        raise RuntimeError("existing output detected; refusing duplicate solves")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    write_status(args.status, phase="starting", pid=os.getpid(), iterations=0, results="none")
    rows = []
    for gain in GAINS:
        for n in GRIDS:
            seed_label = f"gain_{gain:.5f}".replace(".", "_")
            seeds = {}
            for kind in ("positive", "switched"):
                seed_path = args.seed_dir / f"refinement-{kind}-{seed_label}-n{n}.npy"
                reference = seed_reference(args.seed_report, args.seed_dir, n, gain, kind)
                seed = checked_seed(seed_path, (n, n, 48), reference["sha256"])
                seeds[kind] = {"input": reference, "field": seed}
            for m in ORIENTATIONS:
                check_pause(args.pause_marker)
                if time.monotonic() - started > args.max_seconds:
                    raise TimeoutError("bounded 65-minute run limit reached before next solve")
                p, s, detail = solve_one(n, m, gain, seeds["positive"]["field"], seeds["switched"]["field"])
                p_path = args.out_dir / f"positive-{seed_label}-n{n}-m{m}.npy"
                s_path = args.out_dir / f"switched-{seed_label}-n{n}-m{m}.npy"
                np.save(p_path, p, allow_pickle=False); np.save(s_path, s, allow_pickle=False)
                h = angular_hexagon(n, m)
                rows.append(varying_row(
                    gain, n, m, h,
                    {k: v["input"] for k, v in seeds.items()},
                    {"positive": descriptor(p_path, p.shape),
                     "switched": descriptor(s_path, s.shape)},
                    detail, False))
                write_status(args.status, phase="running", pid=os.getpid(), iterations=len(rows),
                             results=f"N{n} M{m} gain={gain:.5f}")
    fixed_rows = make_fixed_rows(args, fixed_source_rows({"rows": rows}), started)
    report = assemble_report(
        rows, {str(m): stock_agreement(37, m) for m in (48, 72)},
        fixed_rows=fixed_rows, source="fresh independent replay")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(args.status, phase="complete", pid=os.getpid(), iterations=len(rows), results="report_written",
                 )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-dir", type=Path, default=Path("Figure38-118/branch_minimum"))
    parser.add_argument("--seed-report", type=Path, default=SEED_REPORT)
    parser.add_argument("--out-dir", type=Path, default=Path("replay/branch_angular"))
    parser.add_argument("--report", type=Path, default=Path("replay/branch-angular.json"))
    parser.add_argument("--status", type=Path, default=Path("replay/branch_angular/status.txt"))
    parser.add_argument("--pause-marker", type=Path)
    parser.add_argument("--max-seconds", type=float, default=3900.0)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--fixed-control", action="store_true")
    args = parser.parse_args()
    if args.fixed_control:
        fixed_control(args)
    elif args.verify_only:
        verify_saved(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
