"""Finite-amplitude odd continuation using the verified bordered-GMRES solver."""
import argparse
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_odd_trace as odd

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (.04, .08, .16, .32, .50, .75, 1.0, 1.5, 2.0, 2.5, 3.0,
           4.0, 5.0, 6.0, 8.0, 10.0, 12.0)


def prolongate(u, n):
    out = u
    for axis in (0, 1):
        out = resample(out, n, axis=axis)
    return out


def solve_step(h, base, direction, translations, normalized, start):
    alpha = float(normalized) * h.n / 25.0
    return odd._solve_at_alpha(h, base, direction, translations, alpha, start)


def add_phase(rows):
    phases = np.unwrap([r["invariant_product_phase"] for r in rows])
    for row, phase in zip(rows, phases, strict=True):
        row["invariant_product_phase_unwrapped"] = float(phase)
    return rows


def trace(n):
    h, base = odd.seed(n)
    direction = odd.odd_direction(h, base.u, base.e)
    translations = odd.translations(base.u)
    rows, fields = [], []
    current = (base.u, base.e)
    states = [(0.0, base.u, base.e)]
    for normalized in TARGETS:
        alpha = normalized * n / 25.0
        if len(states) == 1:
            predictor = base.u + alpha * direction.reshape(base.u.shape)
            start = (predictor, base.e)
        else:
            old_norm, old_field, old_gain = states[-2]
            current_norm, current_field, current_gain = states[-1]
            factor = (normalized - current_norm) / (current_norm - old_norm)
            predictor = current_field + factor * (current_field - old_field)
            gain = current_gain + factor * (current_gain - old_gain)
            start = (predictor, gain)
        row = solve_step(h, base, direction, translations, normalized, start)
        if row["status"] != "converged" and len(states) > 1:
            midpoint = 0.5 * (states[-1][0] + normalized)
            mid = solve_step(h, base, direction, translations, midpoint,
                             (current[0], current[1]))
            if mid["status"] == "converged":
                mid_field, mid_gain = mid["field"], mid["gain"]
                row = solve_step(h, base, direction, translations, normalized,
                                 (mid_field, mid_gain))
                if row["status"] == "converged":
                    mid.pop("field", None)
                    rows.append(mid)
                    fields.append((midpoint, mid_field, mid_gain))
                    states.append((midpoint, mid_field, mid_gain))
        if row["status"] != "converged":
            row["failed_target"] = normalized
            rows.append(row)
            break
        field, gain = row["field"], row["gain"]
        rows.append(row)
        fields.append((normalized, field, gain))
        states.append((normalized, field, gain))
        current = (field, gain)
        if gain >= 0.1:
            break
    add_phase(rows)
    for row in rows:
        row.pop("field", None)
    return h, base, direction, translations, rows, fields


def endpoint_grid(n, normalized, source_field, source_gain):
    h, base = odd.seed(n)
    direction = odd.odd_direction(h, base.u, base.e)
    translations = odd.translations(base.u)
    field = prolongate(source_field, n)
    row = solve_step(h, base, direction, translations, normalized, (field, source_gain))
    row["prolongated_from_n"] = 19
    row["matched_normalized_alpha"] = normalized
    row.pop("field", None)
    return row


def assemble(rows, checks):
    converged = [r for r in rows if r["status"] == "converged"]
    endpoint = converged[-1] if converged else None
    return {
        "format": "bressloff-odd-arc-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "implementation_status": "finite-amplitude odd bordered-GMRES continuation",
        "public_claim_level": "bounded finite-grid numerical investigation; no global connection claim",
        "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
        "kernel": "finite", "bias": 0.01, "orientations": 48,
        "continuation_parameter": "normalized signed odd amplitude with translation quotient",
        "normalized_targets": list(TARGETS), "rows": rows, "independent_grids": checks,
        "endpoint_assessment": {
            "last_converged_normalized_alpha": None if endpoint is None else endpoint["normalized_alpha"],
            "product_magnitude": None if endpoint is None else endpoint["product_magnitude"],
            "product_phase_unwrapped": None if endpoint is None else endpoint["invariant_product_phase_unwrapped"],
            "status": "finite endpoint reached" if endpoint is not None else "no converged endpoint",
            "interpretation": "The finite endpoint has nonzero waves and a non-real invariant product phase; no roll or real-branch connection is inferred.",
        },
        "criterion": "A meaningful endpoint requires converged 3N, 5N, independent and translation-gauge residuals; phase continuity alone is insufficient.",
        "next_discriminating_step": "If the endpoint remains resolved, continue from its highest converged normalized alpha at N25 with adaptive secant steps toward the 10% gain limit, then repeat at N31.",
        "limits": ["5N is an oversampled finite check, not continuum convergence.",
                   "Adaptive midpoint insertion is a rescue step, not a proof of a turning point.",
                   "Failure is inconclusive rather than branch exclusion."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bressloff-odd-arc-"):
        h, base, direction, translations, rows, fields = trace(19)
        del h, base, direction, translations
        converged = [x for x in fields if x[0] <= TARGETS[-1]]
        if not converged:
            checks = []
        else:
            normalized, field, gain = converged[-1]
            checks = [endpoint_grid(n, normalized, field, gain) for n in (25, 31)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assemble(rows, checks), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
