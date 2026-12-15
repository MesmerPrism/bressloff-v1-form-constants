"""Bounded signed-gauge scan of the invariant-phase turn near -pi/2."""
import argparse
import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

import bressloff_odd_arc as arc
import bressloff_odd_trace as odd
from bressloff_oversample import b


TARGETS = tuple(float(x) for x in np.arange(16.0, 22.0 + 0.25, 0.5))
NEAR_TOL = 1.e-10
STRICT_TOL = 1.5e-14
SOURCE_URL = "https://doi.org/10.1098/rstb.2000.0769"
PAUSE_MARKER = "BRESSLOFF_PAUSE_MARKER"


def classify(row):
    values = [row.get(k, np.inf) for k in
              ("residual_p3n", "residual_p5n", "independent_residual_p3n",
               "gauge_residual_inf")]
    if not all(np.isfinite(values)):
        return "unresolved"
    amplitudes = row.get("amplitude_magnitudes", [1.0])
    if amplitudes and min(amplitudes) <= 1.e-8:
        return "unresolved_amplitude_collapse"
    maximum = max(values)
    if maximum <= STRICT_TOL:
        return "converged"
    if maximum <= NEAR_TOL:
        return "converged_near"
    return "unresolved"


def _row_with_phase(row):
    row["strict_status"] = row.get("status")
    row["status"] = classify(row)
    return row


def _secant_start(states, target, n):
    if len(states) < 2:
        normalized, field, gain = states[-1]
        return field, gain
    old_normalized, old_field, old_gain = states[-2]
    current_normalized, current_field, current_gain = states[-1]
    factor = (target - current_normalized) / (current_normalized - old_normalized)
    return (current_field + factor * (current_field - old_field),
            current_gain + factor * (current_gain - old_gain))


def scan(n):
    h, base, direction, translations, prior_rows, prior_fields = arc.trace(n)
    prior_fields = [(float(a), field, float(gain)) for a, field, gain in prior_fields]
    if len(prior_fields) < 2:
        raise ArithmeticError("odd arc did not provide two signed-gauge states")
    states = prior_fields[-2:]
    rows = []
    for target in TARGETS:
        start = _secant_start(states, target, n)
        row = arc.solve_step(h, base, direction, translations, target, start)
        if row["status"] != "converged":
            midpoint = 0.5 * (states[-1][0] + target)
            middle = arc.solve_step(h, base, direction, translations, midpoint,
                                    (states[-1][1], states[-1][2]))
            if middle["status"] == "converged":
                states.append((midpoint, middle["field"], middle["gain"]))
                row = arc.solve_step(h, base, direction, translations, target,
                                     (middle["field"], middle["gain"]))
        row["normalized_alpha"] = float(target)
        row["physical_status"] = row.get("status")
        _row_with_phase(row)
        rows.append(row)
        if row["status"] not in ("converged", "converged_near"):
            break
        states.append((target, row["field"], row["gain"]))
    arc.add_phase(rows)
    fields = [(float(r["normalized_alpha"]), r["field"], float(r["gain"]))
              for r in rows if r["status"] in ("converged", "converged_near")]
    for row in rows:
        row.pop("field", None)
    return {"n": n, "rows": rows, "fields": fields, "base": base,
            "direction": direction, "h": h, "translations": translations}


def n45_check(scan31):
    """One optional N45 correction using the prolonged N31 signed gauge."""
    if not scan31["fields"]:
        return {"status": "not_attempted", "reason": "no accepted N31 state"}
    normalized, field31, gain = scan31["fields"][-1]
    h31, base31, direction31 = scan31["h"], scan31["base"], scan31["direction"]
    h45 = b.Hexagon("even", 45, 48)
    base45 = SimpleNamespace(u=arc.prolongate(base31.u, 45), e=base31.e)
    direction45 = arc.prolongate(direction31.reshape(h31.mode.shape), 45).ravel()
    direction45 /= np.linalg.norm(direction45)
    translations45 = odd.translations(base45.u)
    start45 = arc.prolongate(field31, 45)
    row = arc.solve_step(h45, base45, direction45, translations45,
                         normalized, (start45, gain))
    row["normalized_alpha"] = normalized
    row["prolongated_from_n"] = 31
    row["status"] = classify(row)
    row.pop("field", None)
    return row


def turn_summary(rows):
    accepted = [r for r in rows if r["status"] in ("converged", "converged_near")]
    if not accepted:
        return {"phase_max_alpha": None, "phase_max": None,
                "gain_reversal": None, "amplitude_collapse": None,
                "solution_fold_claim": False}
    peak = max(accepted, key=lambda r: r["invariant_product_phase_unwrapped"])
    gains = [r["gain"] for r in accepted]
    amplitudes = [min(r["amplitude_magnitudes"]) for r in accepted]
    return {
        "phase_max_alpha": peak["normalized_alpha"],
        "phase_max": peak["invariant_product_phase_unwrapped"],
        "phase_distance_from_negative_pi_over_two": abs(peak["invariant_product_phase_unwrapped"] + np.pi/2),
        "gain_reversal": bool(any(b <= a for a, b in zip(gains, gains[1:]))),
        "amplitude_collapse": bool(min(amplitudes) <= 1.e-8),
        "minimum_amplitude_sampled": min(amplitudes),
        "solution_fold_claim": False,
        "interpretation": "phase extremum diagnostic only; not a solution-fold claim",
    }


def assemble(scans, n45):
    grid_summaries = {str(s["n"]): turn_summary(s["rows"]) for s in scans}
    return {
        "format": "bressloff-phase-turn-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001", "source_url": SOURCE_URL,
        "implementation_status": "independent signed-gauge phase-turn scan using odd-trace/odd-arc GMRES",
        "public_claim_level": "bounded finite-grid phase-extremum diagnostic; no fold or endpoint claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "kernel": "finite", "bias": 0.01, "orientations": 48,
        "continuation_parameter": "normalized signed odd amplitude",
        "targets": list(TARGETS), "acceptance_limit": NEAR_TOL,
        "strict_limit": STRICT_TOL, "grids": grid_summaries,
        "rows": {str(s["n"]): s["rows"] for s in scans},
        "n45_prolonged_check": n45,
        "grid_dependent_phase_turn_shift": {
            str(s["n"]): grid_summaries[str(s["n"])] ["phase_max_alpha"] for s in scans
        },
        "gain_reversal_ruled_out_at_sampled_points": all(not x["gain_reversal"] for x in grid_summaries.values()),
        "amplitude_collapse_ruled_out_at_sampled_points": all(not x["amplitude_collapse"] for x in grid_summaries.values()),
        "conclusion": "The sampled phase maximum is reported as a turn diagnostic only; it neither proves a solution fold nor excludes a later phase turn.",
        "next_discriminating_step": "Refine both sides of each grid's phase maximum with <=0.125 normalized-alpha steps, then repeat the matched-gain N31/N45 correction and distinguish phase turning from a gain fold.",
        "limits": ["A phase extremum is not a fold of the stationary solution.",
                   "5N residuals and finite-grid agreement do not establish continuum convergence.",
                   "Failed or relaxed rows are inconclusive rather than branch exclusion."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pause = os.environ.get(PAUSE_MARKER)
    if pause and Path(pause).exists():
        raise SystemExit("pause marker present; refusing to launch")
    with tempfile.TemporaryDirectory(prefix="bressloff-phase-turn-"):
        scans = [scan(n) for n in (25, 31)]
        n45 = n45_check(scans[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assemble(scans, n45), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
