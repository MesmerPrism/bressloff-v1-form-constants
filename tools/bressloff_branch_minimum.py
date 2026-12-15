"""Refine the low-gain positive-match distance bracket at N37 and N45."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_connection as cn
import bressloff_odd_compare as odd_compare
import bressloff_orbit_distance as orbit
import bressloff_positive_extension as pe
from bressloff_oversample import Padded, independent_rhs
from scipy.signal import resample


GAINS = (0.009275990963731974, 0.01041485976963693, 0.014376592161769963)
LABELS = ("lower_flank", "central", "upper_flank")
REFINEMENT_GAINS = (0.01030, 0.01032, 0.01034, 0.010598462449676424, 0.011553728575541886)
REFINEMENT_LABELS = ("gain_0_01030", "gain_0_01032", "gain_0_01034", "quadratic_proposal", "alpha8_gain")
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def interpolate_field(field, n):
    out = field
    for axis in (0, 1):
        out = resample(out, n, axis=axis)
    return out


def write_status(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{key}={value}" for key, value in values.items()) + "\n", encoding="utf-8")


def checked_field(path, expected_hash):
    if not path.exists() or sha256(path) != expected_hash:
        raise ValueError(f"input hash mismatch: {path}")
    field = np.load(path, allow_pickle=False)
    if field.shape != (31, 31, 48) or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid N31 input: {path}")
    return field


def metrics(h, field, excess):
    amps = pe.amplitudes(h, field)
    product = np.prod(amps)
    a3, a5 = Padded(h, 3 * h.n, excess), Padded(h, 5 * h.n, excess)
    return {
        "amplitudes_complex": [[float(z.real), float(z.imag)] for z in amps],
        "amplitude_magnitudes": [float(abs(z)) for z in amps],
        "product_complex": [float(product.real), float(product.imag)],
        "product_magnitude": float(abs(product)),
        "product_phase": float(np.angle(product)),
        "ratio_magnitude": float(2 * abs(amps[0]) / (abs(amps[1]) + abs(amps[2]))),
        "residual_3n": float(np.max(abs(a3.rhs(field)))),
        "residual_5n": float(np.max(abs(a5.rhs(field)))),
        "independent_residual_3n": float(np.max(abs(independent_rhs(a3, field)))),
        "independent_residual_5n": float(np.max(abs(independent_rhs(a5, field)))),
        "rms": float(np.sqrt(np.mean(field * field))),
    }


def solve_pair(n, gain, positive_seed, switched_seed, previous_switched_phase=None):
    h = cn.b.Hexagon("even", n, 48)
    positive = cn.Corrector(h).correct(interpolate_field(positive_seed, n), gain)
    switched_result = odd_compare.fixed_gain_correct(
        h, interpolate_field(switched_seed, n), gain)
    if switched_result["status"] not in ("converged", "converged_relaxed"):
        raise ArithmeticError(f"switched corrector unresolved at N{n}, gain {gain}")
    pm, sm = metrics(h, positive, gain), metrics(h, switched_result["field"], gain)
    phase_delta = None if previous_switched_phase is None else float(np.angle(np.exp(
        1j * (sm["product_phase"] - previous_switched_phase))))
    guards = {
        "positive_phase_near_zero": abs(pm["product_phase"]) <= 1e-8,
        "positive_unequal": pm["ratio_magnitude"] > 1.2,
        "switched_unequal": sm["ratio_magnitude"] > 1.2,
        "positive_nonzero": min(pm["amplitude_magnitudes"]) > 1e-8,
        "switched_nonzero": min(sm["amplitude_magnitudes"]) > 1e-8,
        "positive_residuals": max(pm["residual_3n"], pm["residual_5n"], pm["independent_residual_3n"], pm["independent_residual_5n"]) < 5e-10,
        "switched_residuals": max(sm["residual_3n"], sm["residual_5n"], sm["independent_residual_3n"], sm["independent_residual_5n"]) < 5e-9,
        "no_phase_jump": phase_delta is None or abs(phase_delta) < 0.35,
    }
    if not all(guards.values()):
        raise ArithmeticError(f"branch guard failed at N{n}, gain {gain}: {guards}")
    return positive, switched_result["field"], {
        "gain": gain, "grid": f"N{n} M48", "positive": pm, "switched": sm,
        "phase_delta_from_previous": phase_delta, "guards": guards,
        "switched_status": switched_result["status"],
        "translation_gauge_residual": switched_result["translation_gauge_residual"],
    }


def save_field(path, field):
    np.save(path, field, allow_pickle=False)
    return {"path": path.name, "sha256": sha256(path), "shape": list(field.shape)}


def quadratic_proposal(xs, ys):
    coeff = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), 2)
    if coeff[0] <= 0:
        return {"coefficients_descending": coeff.tolist(), "proposal_gain": None, "reason": "nonconvex sampled quadratic"}
    proposal = float(-coeff[1] / (2 * coeff[0]))
    return {"coefficients_descending": coeff.tolist(), "proposal_gain": proposal, "reason": "proposal only; not a continuous-minimum claim"}


def refinement_rows(args, prior):
    marker = args.pause_marker
    central = next(row for row in prior["rows"] if row["label"] == "central")
    positive_ref = central["input_n31_fields"]["positive"]
    switched_ref = central["input_n31_fields"]["switched"]
    positive_seed = checked_field(args.positive_dir / positive_ref["path"], positive_ref["sha256"])
    switched_seed = checked_field(args.positive_dir / switched_ref["path"], switched_ref["sha256"])
    rows = []
    started = time.monotonic()
    pairs = list(zip(REFINEMENT_LABELS, REFINEMENT_GAINS))
    for label, gain in pairs:
        if marker and marker.exists():
            write_status(args.status, phase="paused", solver_pid=os.getpid(), completed=len(rows), outputs=args.out.as_posix())
            raise SystemExit("pause marker appeared; stopping before next refinement solve")
        previous_phase = None if not rows else rows[-1]["n37"]["switched"]["product_phase"]
        p37, s37, m37 = solve_pair(37, gain, positive_seed, switched_seed, previous_phase)
        d37 = orbit.orbit_distance(p37, s37, grid=1024)
        previous_phase45 = None if not rows else rows[-1]["n45"]["switched"]["product_phase"]
        p45, s45, m45 = solve_pair(45, gain, positive_seed, switched_seed, previous_phase45)
        d45 = orbit.orbit_distance(p45, s45, grid=1024)
        stem = label
        p37_desc = save_field(args.out_dir / f"refinement-positive-{stem}-n37.npy", p37)
        s37_desc = save_field(args.out_dir / f"refinement-switched-{stem}-n37.npy", s37)
        p45_desc = save_field(args.out_dir / f"refinement-positive-{stem}-n45.npy", p45)
        s45_desc = save_field(args.out_dir / f"refinement-switched-{stem}-n45.npy", s45)
        rows.append({
            "label": label, "gain": gain,
            "input_n31_fields": {"positive": positive_ref, "switched": switched_ref},
            "seed_identity": "verified original alpha8 N31 pair",
            "n37": {"positive": m37["positive"], "switched": m37["switched"], "orbit_distance_1024": d37, "fields": {"positive": p37_desc, "switched": s37_desc}, "guards": m37["guards"]},
            "n45": {"positive": m45["positive"], "switched": m45["switched"], "orbit_distance_1024": d45, "fields": {"positive": p45_desc, "switched": s45_desc}, "guards": m45["guards"]},
        })
        write_status(args.status, phase="refinement_accepted", solver_pid=os.getpid(), completed=label, gain=gain, n37_upper=d37["global_upper"], n45_upper=d45["global_upper"], timing_seconds=round(time.monotonic() - started, 3), outputs=args.out.as_posix())
    return rows


def run_refinement(args):
    if args.pause_marker and args.pause_marker.exists():
        raise SystemExit("pause marker present; refusing to launch")
    started = time.monotonic()
    prior = json.loads(args.out.read_text(encoding="utf-8"))
    if "refinement" in prior:
        raise ValueError("refinement already present; refusing duplicate computation")
    write_status(args.status, phase="refinement_starting", solver_pid=os.getpid(), outputs=args.out.as_posix(), timing_seconds=0)
    with tempfile.TemporaryDirectory(prefix="bressloff-branch-minimum-refinement-"):
        rows = refinement_rows(args, prior)
    prior["refinement"] = {
        "implementation_status": "five exact-gain N37/N45 refinements from verified alpha8 N31 seeds",
        "exact_gains": list(REFINEMENT_GAINS),
        "seed_identity": "original alpha8 N31 pair; input hashes verified against prior report",
        "rows": rows,
        "comparison_rule": "optimized upper brackets are compared with lower brackets; overlapping bounds are inconclusive",
        "optimized_upper_field": "rows[*].n37.orbit_distance_1024.global_upper and rows[*].n45.orbit_distance_1024.global_upper",
        "limits": ["These five samples refine the finite-grid bracket but do not establish a continuous or global minimum.", "The quadratic proposal is tested as one exact gain, not treated as an interpolated result.", "Candidate RMS values are retained outside the rotated-square orbit correlation bracket and are not omitted from the report."],
        "reproducible_cli": "python tools/bressloff_branch_minimum.py --refinement-only --prior-report reports/bressloff-positive-match.json --positive-dir Figure38-117/positive_match --out-dir Figure38-118/branch_minimum --out replay/branch-minimum.json --status Figure38-118/branch_minimum/status.txt",
    }
    prior["next_discriminating_step"] = "Compare the adaptive translation intervals and the signs of the distance derivatives at the nearby gains."
    args.out.write_text(json.dumps(prior, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(args.status, phase="refinement_complete", solver_pid=os.getpid(), outputs=args.out.as_posix(), rows=len(rows), timing_seconds=round(time.monotonic() - started, 3))
    return prior


def run(args):
    marker = args.pause_marker
    if marker and marker.exists():
        raise SystemExit("pause marker present; refusing to launch")
    started = time.monotonic()
    write_status(args.status, phase="starting", solver_pid=os.getpid(), outputs=args.out.as_posix(), timing_seconds=0)
    prior = json.loads(args.prior_report.read_text(encoding="utf-8"))
    central = prior["quarter"]
    # The N31 seeds are independently verified disk arrays: alpha 8 for the
    # central point, and the two saved midpoint endpoints for the flanks.
    seed_refs = {
        "lower_flank": prior["midpoints"][0]["seed_provenance"],
        "central": central["seed_provenance"],
        "upper_flank": prior["midpoints"][1]["seed_provenance"],
    }
    all_rows = []
    with tempfile.TemporaryDirectory(prefix="bressloff-branch-minimum-"):
        for label, gain in zip(LABELS, GAINS):
            if marker and marker.exists():
                write_status(args.status, phase="paused", solver_pid=os.getpid(), outputs=args.out.as_posix())
                raise SystemExit("pause marker appeared; stopping before next solve")
            refs = seed_refs[label]
            positive_ref = refs["positive"].get("field", refs["positive"])
            switched_ref = refs["switched"].get("field", refs["switched"])
            pos_path = args.positive_dir / positive_ref["path"]
            sw_path = args.positive_dir / switched_ref["path"]
            positive_seed = checked_field(pos_path, positive_ref["sha256"])
            switched_seed = checked_field(sw_path, switched_ref["sha256"])
            previous_phase = None
            if label != "lower_flank":
                previous_phase = all_rows[-1]["n37"]["switched"]["product_phase"]
            p37, s37, m37 = solve_pair(37, gain, positive_seed, switched_seed, previous_phase)
            d37 = orbit.orbit_distance(p37, s37, grid=1024)
            previous_phase45 = None
            if label != "lower_flank":
                previous_phase45 = all_rows[-1]["n45"]["switched"]["product_phase"]
            # N45 is restarted directly from verified N31 inputs, independent
            # of the N37 corrector, to separate spatial resolution from path reuse.
            p45, s45, m45 = solve_pair(45, gain, positive_seed, switched_seed, previous_phase45)
            d45 = orbit.orbit_distance(p45, s45, grid=1024)
            p37_desc = save_field(args.out_dir / f"positive-{label}-n37.npy", p37)
            s37_desc = save_field(args.out_dir / f"switched-{label}-n37.npy", s37)
            p45_desc = save_field(args.out_dir / f"positive-{label}-n45.npy", p45)
            s45_desc = save_field(args.out_dir / f"switched-{label}-n45.npy", s45)
            all_rows.append({"label": label, "gain": gain, "input_n31_fields": {"positive": positive_ref, "switched": switched_ref}, "n37": {"positive": m37["positive"], "switched": m37["switched"], "orbit_distance_1024": d37, "fields": {"positive": p37_desc, "switched": s37_desc}, "guards": m37["guards"]}, "n45": {"positive": m45["positive"], "switched": m45["switched"], "orbit_distance_1024": d45, "fields": {"positive": p45_desc, "switched": s45_desc}, "guards": m45["guards"]}})
            write_status(args.status, phase="accepted", solver_pid=os.getpid(), completed=label, gain=gain, n37_upper=d37["global_upper"], n45_upper=d45["global_upper"], timing_seconds=round(time.monotonic() - started, 3), outputs=args.out.as_posix())
    xs = [r["gain"] for r in all_rows]
    ys = [r["n37"]["orbit_distance_1024"]["global_upper"] for r in all_rows]
    proposal = quadratic_proposal(xs, ys)
    report = {
        "format": "bressloff-branch-minimum-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "bounded independent N37/N45 positive-match low-gain bracket", "public_claim_level": "finite-grid sampled minimum diagnostic; no global connection claim", "rights_status": "generated summary metrics only", "calibration_claim_allowed": False, "orientations": 48, "bias": 0.01, "reference_for_distance": "positive field at the same grid and gain", "translation_grid": 1024, "input_report": "reports/bressloff-positive-match.json", "input_n31_seed_directory": "Figure38-117/positive_match", "n31_seed_hashes_verified": True, "rows": all_rows, "local_quadratic_proposal_from_n37": proposal, "evidence": {"sampled_minimum": "central row has the smallest N37 upper bracket of the first three samples" if ys[1] == min(ys) else "central row is not the smallest N37 sampled upper bracket", "disjoint_bracket": all_rows[1]["n45"]["orbit_distance_1024"]["global_upper"] < all_rows[0]["n45"]["orbit_distance_1024"]["global_lower"] and all_rows[1]["n45"]["orbit_distance_1024"]["global_upper"] < all_rows[2]["n45"]["orbit_distance_1024"]["global_lower"]}, "limits": ["Three gain samples and a quadratic fit do not establish a continuous or global minimum.", "Orbit brackets are finite N37/N45,M48 torus diagnostics with positive reference normalization.", "No branch connection, symmetry identification beyond the guarded phases, or continuum conclusion follows."], "next_discriminating_step": "Test the quadratic proposal at N45 from the saved central/flank fields, then add a disjoint two-sided N45 bracket around it with independently restarted correctors.", "reproducible_cli": "python tools/bressloff_branch_minimum.py --prior-report reports/bressloff-positive-match.json --positive-dir Figure38-117/positive_match --out-dir Figure38-118/branch_minimum --out replay/branch-minimum.json --status Figure38-118/branch_minimum/status.txt"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_status(args.status, phase="complete", solver_pid=os.getpid(), outputs=args.out.as_posix(), rows=len(all_rows), timing_seconds=round(time.monotonic() - started, 3))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-report", type=Path, required=True)
    parser.add_argument("--positive-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path)
    parser.add_argument("--refinement-only", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.refinement_only:
        run_refinement(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
