"""Bounded full-physics Ritz probe for the verified switched N45 field.

This consumes only the assigned generated field.  It does not correct or
continue the stationary state; the 3N/5N calculations are linear response
probes at the supplied field.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from bressloff_response_ritz import response_ritz
from bressloff_angular_defect import digest

import bressloff_beyond as beyond
from bressloff_odd_switch import _translations
from bressloff_oversample import Padded, b


N = 45
M = 48
EXCESS = .10
RESPONSE_FACTORS = (3, 5)
SEED = 4510


def orthogonal_projector(translations):
    """Return an orthogonal projector, rejecting a rank-deficient gauge."""
    t = np.asarray(translations, dtype=float)
    if t.ndim != 2 or t.shape[1] != 2 or np.linalg.matrix_rank(t, tol=1.e-12) != 2:
        raise ValueError("translation basis is not rank two")
    q, _ = np.linalg.qr(t, mode="reduced")
    return q[:, :2]


def probe_operator(h, field, factor, q):
    """Solve the projected, non-even Ritz problem at one response sampling."""
    padded = Padded(h, factor * h.n, EXCESS)
    _, slope = b.response(padded.lift(field), h.bias)
    if not np.isfinite(slope).all() or np.any(slope <= 0):
        raise ValueError("response slope must be finite and positive")

    def jac_action(vector):
        return padded.derivative(vector.reshape(field.shape), slope).ravel()

    def metric(vector):
        return padded.project(slope * padded.lift(vector.reshape(field.shape))).ravel()

    defect = float(np.max(np.abs(padded.rhs(field))))
    if not defect <= 1e-10:
        raise ValueError("Stationary residual exceeds the endpoint tolerance")
    seeds = np.vstack([h.waves.real, h.waves.imag]).T
    result = response_ritz(metric, jac_action, q, seeds, 36)
    return dict(response_grid=factor*h.n, stationary_defect=defect,
                translation_residuals=[float(np.linalg.norm(jac_action(x))) for x in q.T],
                operator="Full physical Jacobian, slope-weighted metric on the padded grid",
                **result)


def analyze(field):
    field = np.asarray(field)
    expected = (N, N, M)
    if field.shape != expected or not np.isrealobj(field) or field.dtype.kind not in "fc":
        raise ValueError(f"expected real field with shape {expected}")
    field = np.asarray(field, dtype=float)
    if not np.isfinite(field).all() or np.linalg.norm(field) == 0:
        raise ValueError("field must be finite and nonzero")
    h = beyond.Hexagon("even", N, M)
    amps = h.waves.conj() @ field.ravel() / field.size
    if min(abs(amps)) < .05 or abs(np.angle(np.prod(amps))+1.578) > .35:
        raise ValueError("Wrong switched branch")
    q = orthogonal_projector(_translations(field))
    rows = [probe_operator(h, field, factor, q) for factor in RESPONSE_FACTORS]
    rates = [row["leading"]["ritz_rate"] for row in rows]
    residuals = [row["leading"]["projected_eigen_residual"] for row in rows]
    lower = min(rates)
    if lower > 1e-10:
        status = "signed_instability_witness"
    else:
        status = "unresolved_at_bounded_cutoffs"
    return {
        "format": "bressloff-switched-growth-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded switched-state full non-even Ritz and eigen-residual probe",
        "public_claim_level": "finite-field diagnostic; no continuation or endpoint solve",
        "calibration_claim_allowed": False,
        "rights_status": "generated summary metrics only",
        "field": {"shape": list(field.shape), "rms": float(np.sqrt(np.mean(field * field)))},
        "retained_grid": N, "orientations": M, "bias": .01, "excess": EXCESS,
        "translation_basis": "spectral x/y derivatives of supplied field, removed in the slope-weighted response metric",
        "physics": "full non-even field space; no inversion-even restriction",
        "response_factors": list(RESPONSE_FACTORS), "rows": rows,
        "comparison": {"ritz_rates": rates, "projected_residuals": residuals,
                       "minimum_ritz_witness": float(lower), "status": status},
        "limits": [
            "The supplied field is probed as-is; no endpoint correction or continuation was run.",
            "3N and 5N are response-sampling comparisons at fixed retained N=45, not a continuum bound.",
            "If the signed lower margin is nonpositive, the result is unresolved rather than stable or unstable.",
            "A positive Ritz quotient witnesses a positive eigenvalue by self-adjointness in the response metric. The quotient need not be an eigenvalue.",
        ],
        "next_discriminating_step": "If unresolved, independently verify the stationary field residual at 5N, then repeat the same projected probe at a separately generated field or higher response sampling; do not infer persistence of a near-onset mode.",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--field", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    marker = os.environ.get("BRESSLOFF_PAUSE_MARKER")
    if marker and Path(marker).exists():
        raise SystemExit("pause marker present; refusing to launch")
    with TemporaryDirectory(prefix="bressloff-switched-growth-"):
        field = np.load(args.field, allow_pickle=False)
        report = analyze(field)
        report["field"]["sha256"] = digest(args.field)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
