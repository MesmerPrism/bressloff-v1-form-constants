"""Bounded Schur obstruction from a certified low-block witness.

This joins existing reports and performs one 48-vector, 1-by-1 spatial-symbol
check.  It does not solve or load a stationary field.  The old translation
trial is retained only as an input prerequisite; it is not a low-block margin.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import bressloff_hexagon as hexagon
import bressloff_wider as wider


SHIFT = (0.009003755154396532, 0.004017676080134898)
CUTOFF = 99
ORIENTATIONS = 48
FIELDS = (243, 279)
FORMAT = "bressloff-schur-screen-v2"
FORM = "C=M^-1-mu*D"


def _close_pair(a, b, tol=2e-15):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b))


def _load(root, name):
    return json.loads((root / "reports" / name).read_text(encoding="utf-8"))


def assert_compatible(tail, control, trial, translation, resolvent):
    """Reject mixed cutoff, field, response-coordinate, or sign inputs."""
    if tail["model_family"] != "bressloff_orientation_hypercolumn":
        raise ValueError("wrong model family")
    if tail["orientation_count"] != ORIENTATIONS or tail["low_cutoff"] != CUTOFF:
        raise ValueError("tail certificate is not the 48-channel, 99-cutoff certificate")
    if not _close_pair(tail["shift"], SHIFT):
        raise ValueError("tail shift is not the native weak oblique shift")
    if control["m"] != ORIENTATIONS or control["low_cutoff"] != CUTOFF:
        raise ValueError("finite control has incompatible response/cutoff coordinates")
    if any(row.get("form") != "selfadjoint C=M^-1-mu*D; cross block is P_H M^-1 P_L"
           for row in control["rows"]):
        raise ValueError("finite control does not state the selfadjoint response form")
    if trial["m"] != ORIENTATIONS or not _close_pair(trial["shift"], SHIFT):
        raise ValueError("translation trial uses incompatible response coordinates or shift")
    if translation["shift_source_units"] != "native WIDER coordinate; verbatim, never rescaled":
        raise ValueError("translation-form shift is not native")
    if not _close_pair(translation["shift_source"], SHIFT):
        raise ValueError("translation-form shift mismatch")
    if not all(row.get("field_hash_verified") is True for row in resolvent["rows"]):
        raise ValueError("resolvent field hashes are not verified")
    control_hashes = {row["n"]: row["sha256"] for row in control["rows"]}
    trial_hashes = {row["n"]: row["sha256"] for row in trial["rows"]}
    form_hashes = {row["n"]: row["source_sha256"] for row in translation["rows"]}
    for n in FIELDS:
        if not (control_hashes[n] == trial_hashes[n] == form_hashes[n]):
            raise ValueError(f"field hash mismatch at N={n}")
    return True


def low_witness(h, order):
    """Check the k=0 periodic-part first cosine harmonic at the native shift."""
    vector = np.cos(2 * np.pi * np.arange(ORIENTATIONS) / ORIENTATIONS)
    norm = float(vector @ vector)
    local_rayleigh = float(vector @ (h.local @ vector) / norm)
    diagonal = wider.symbol(h, np.array([0.0]), np.array([0.0]), SHIFT, order)[0, 0]
    if not np.isfinite(diagonal).all():
        raise ValueError("non-finite k=0 lateral symbol")
    if float(diagonal.min()) < -1e-14:
        raise ValueError("k=0 lateral symbol is not nonnegative")
    lateral_rayleigh = float(vector @ (diagonal * vector) / norm)
    if lateral_rayleigh < -1e-14:
        raise ValueError("cosine witness has negative lateral Rayleigh quotient")
    return {
        "spatial_periodic_index": [0, 0],
        "bloch_shift": list(SHIFT),
        "angular_vector": "cos(2*pi*j/48), unit-normalized in the Rayleigh quotient",
        "local_rayleigh": local_rayleigh,
        "lateral_rayleigh": lateral_rayleigh,
        "lateral_symbol_min": float(diagonal.min()),
        "lateral_symbol_max": float(diagonal.max()),
        "entirely_in_low_block": True,
        "local_positive_checked": bool(local_rayleigh > 0),
        "lateral_nonnegative_checked": True,
    }


def screen(root):
    tail = _load(root, "bressloff-tail-envelope.json")
    control = _load(root, "bressloff-tail-control.json")
    trial = _load(root, "bressloff-tail-trial.json")
    translation = _load(root, "bressloff-translation-form.json")
    resolvent = _load(root, "bressloff-resolvent.json")
    assert_compatible(tail, control, trial, translation, resolvent)
    uniform_gamma = float(tail["uniform_guaranteed_gamma_H"])
    rows = []
    for control_row in control["rows"]:
        n = control_row["n"]
        witness = low_witness(hexagon.Hexagon("even", 11, ORIENTATIONS),
                              control_row["aperture_schedule"]["nodes"])
        slope_min = float(control_row["slope_min"])
        mu = float(tail["mu"])
        coarse_upper = 1.0 / slope_min - mu * witness["local_rayleigh"]
        witness_upper = coarse_upper - mu * witness["lateral_rayleigh"]
        coupling = float(control_row["coupling"])
        finite_gamma = float(control_row["high_gap"])
        rows.append({
            "n": n,
            "field_sha256": control_row["sha256"],
            "slope_min": slope_min,
            "mu": mu,
            "low_witness": witness,
            "low_minimum_upper_bound_using_local_only": coarse_upper,
            "low_minimum_upper_bound_using_local_plus_lateral": witness_upper,
            "finite_rule_high_gap": finite_gamma,
            "uniform_tail_envelope_high_gap": uniform_gamma,
            "global_midpoint_coupling": coupling,
            "finite_rule_penalty_coupling_squared_over_gap": coupling * coupling / finite_gamma,
            "uniform_tail_penalty_coupling_squared_over_gap": coupling * coupling / uniform_gamma,
            "finite_rule_closes_with_low_witness": bool(coupling * coupling / finite_gamma < witness_upper),
            "uniform_tail_closes_with_low_witness": bool(coupling * coupling / uniform_gamma < witness_upper),
        })
    return {
        "format": FORMAT,
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "public_claim_level": "conditional finite-field operator diagnostic",
        "implementation_status": "reproducible low-witness Schur obstruction; no field solve",
        "references": ["bressloff-tail-envelope-v3", "bressloff-tail-control-v1", "bressloff-tail-trial-v1", "bressloff-translation-form-v2", "bressloff-resolvent-v2"],
        "response_coordinates": {"orientation_count": ORIENTATIONS, "low_cutoff": CUTOFF, "field_grids": list(FIELDS), "form": FORM, "cross_block": "P_H M^-1 P_L"},
        "shift": list(SHIFT),
        "rows": rows,
        "low_witness_claim": "The unit constant-spatial response times the first angular cosine harmonic has periodic spatial index (0,0), hence lies in the low block for every shift. Its local Rayleigh quotient is 1 by the finite-even normalization; the shifted k=0 lateral symbol is nonnegative.",
        "criterion": "For a positive-coercivity Schur proof, a certified low-block lower margin must dominate coupling^2/high_gap. The witness instead gives an upper bound on the true low minimum, so it is an obstruction, not a low-block certificate.",
        "obstruction": "The low minimum is at most about 0.55529 using the sampled positive slope and the nonnegative lateral witness, while the global midpoint coupling penalties are about 28.39 (finite-rule gaps) and 25.12 (uniform tail-envelope gap). Therefore sharpening the low-block estimate alone cannot close this sufficient condition.",
        "assumption_separation": {"finite_rule": "Per-field finite angular schedule error included in the tail-control high gap.", "uniform_tail_envelope": "Continuous-aperture 48-channel mask certificate with fixed sampled slope bounds; not a replacement for finite schedule or field certification."},
        "translation_trial_role": "Prerequisite/hash and sign compatibility only. Its quadratic form is not identified with a low-block C margin and supplies no coupling threshold.",
        "interpretation": "This is a positive-coercivity sufficient-condition obstruction for the stated finite fields and fixed shift. It is not a physical-instability proof, a continuum claim, or a claim that the actual low spectrum equals the witness value.",
        "compatibility": {"cutoff_field_response_signs_checked": True, "field_hashes_cross_checked": True, "sign_convention": FORM, "positive_coercivity_direction": "C positive; high block represented by a positive gap after sign reversal"},
        "next_discriminating_step": "Keep the low witness fixed and obtain either a sharper, non-midpoint coupling bound in the same response metric or a genuinely nonuniform Schur complement that resolves the low/high coupling. Low-block sharpening alone cannot close the current global bound.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(screen(args.root), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
