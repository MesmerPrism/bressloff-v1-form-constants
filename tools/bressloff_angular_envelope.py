"""Uniform continuous-aperture high-block envelope for the 96-channel WIDER matrix.

This is an operator-only certificate.  It does not load or solve a field.
"""
import argparse
import json
import os
from fractions import Fraction
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

import bressloff_angular_defect as angular_defect
import bressloff_joint as joint
import bressloff_tail_envelope as prior
from bressloff_tail_control import minimum_high_radius
from scipy.integrate import quad


ORIENTATIONS = 96
MASK_WIDTH = 64
INTEGER_SCALE = 10**15
ROUNDING_MARGIN = Fraction(1, 100000000)
BOUND_UPPER = Fraction(1001494, 1000000)


class CertificateFailure(ValueError):
    pass


def local_data():
    """Return the stored raw matrix and an independent quadrature comparison."""
    stored = angular_defect.physical_local(ORIENTATIONS)
    independent, harmonics = independent_local()
    difference = float(np.max(np.abs(stored - independent)))
    if difference > 1e-13:
        raise CertificateFailure(f"independent angular normalization mismatch: {difference}")
    if not np.isfinite(stored).all():
        raise CertificateFailure("96-channel local matrix contains non-finite values")
    return stored, difference, harmonics


def independent_local():
    """Build the 96-channel kernel with independent weighted quadrature and DFT."""
    width = np.pi / 9.0
    broad = np.pi / 3.0

    def kernel(t):
        return (np.exp(-0.5 * (t / width) ** 2) / width -
                np.exp(-0.5 * (t / broad) ** 2) / broad)

    harmonics = np.asarray([
        2.0 * quad(kernel, 0.0, np.pi / 2.0, weight="cos", wvar=2.0 * k,
                   epsabs=2e-14, epsrel=2e-14, limit=200)[0]
        for k in range(ORIENTATIONS // 2 + 1)])
    harmonics /= harmonics[1]
    indices = np.arange(ORIENTATIONS)
    difference = indices[:, None] - indices[None, :]
    values = np.zeros((ORIENTATIONS, ORIENTATIONS), dtype=float)
    for k in range(ORIENTATIONS):
        values += harmonics[min(k, ORIENTATIONS - k)] * np.cos(
            2.0 * np.pi * k * difference / ORIENTATIONS)
    return values / ORIENTATIONS, harmonics


def mask(start):
    if not 0 <= start < ORIENTATIONS:
        raise ValueError("mask start must be an orientation index")
    result = np.zeros(ORIENTATIONS)
    result[(start + np.arange(MASK_WIDTH)) % ORIENTATIONS] = 1.0
    return result


def mask_envelope(local, tau):
    rows = []
    for start in range(ORIENTATIONS):
        current = mask(start)
        rows.append({"start": start, "lambda_max": float(np.linalg.eigvalsh(
            local + tau * np.diag(current))[-1])})
    return max(rows, key=lambda row: row["lambda_max"]), rows


def bareiss_principal_pivots(matrix):
    """Fraction-free leading pivots; positivity proves SPD by Sylvester."""
    work = [list(map(int, row)) for row in matrix]
    if any(work[i][j] != work[j][i] for i in range(len(work)) for j in range(len(work))):
        raise CertificateFailure("Bareiss input is not exactly symmetric")
    pivots = []
    previous = 1
    for k in range(len(work)):
        pivot = work[k][k]
        pivots.append(pivot)
        if pivot <= 0:
            return pivots, False
        for i in range(k + 1, len(work)):
            for j in range(k + 1, len(work)):
                work[i][j] = (pivot * work[i][j] - work[i][k] * work[k][j]) // previous
        previous = pivot
    return pivots, True


def exact_mask_certificate(local, bound_upper=BOUND_UPPER):
    """Check every 64-of-96 mask after outward rounding and loading."""
    symmetric = (local + local.T) / 2.0
    rounded = np.rint(symmetric * INTEGER_SCALE).astype(object)
    integer = [[int(rounded[i, j]) for j in range(ORIENTATIONS)]
               for i in range(ORIENTATIONS)]
    if any(integer[i][j] != integer[j][i]
           for i in range(ORIENTATIONS) for j in range(ORIENTATIONS)):
        raise CertificateFailure("rounded local matrix is not symmetric")
    error = Fraction(0)
    for i in range(ORIENTATIONS):
        row_error = Fraction(0)
        for j in range(ORIENTATIONS):
            raw_average = (Fraction.from_float(float(local[i, j])) +
                           Fraction.from_float(float(local[j, i]))) / 2
            sym_float = Fraction.from_float(float(symmetric[i, j]))
            row_error += (abs(raw_average - Fraction(integer[i][j], INTEGER_SCALE)) +
                          abs(raw_average - sym_float))
        error = max(error, row_error)
    if error > ROUNDING_MARGIN:
        raise CertificateFailure("rounding margin does not cover local input error")
    tau_upper = prior.TAU_UPPER
    common = INTEGER_SCALE * tau_upper.denominator * bound_upper.denominator * ROUNDING_MARGIN.denominator
    # Verify the rounded local matrix is exactly circulant.  Cyclic shifts of
    # a contiguous mask are then permutation-congruent, so one exact Bareiss
    # elimination proves all 96 rotations without storing 96 pivot vectors.
    if any(integer[i][j] != integer[(i + 1) % ORIENTATIONS][(j + 1) % ORIENTATIONS]
           for i in range(ORIENTATIONS) for j in range(ORIENTATIONS)):
        raise CertificateFailure("rounded 96-channel local matrix is not circulant")
    current = mask(0)
    matrix = []
    for i in range(ORIENTATIONS):
        row = []
        for j in range(ORIENTATIONS):
            value = -integer[i][j] * (common // INTEGER_SCALE)
            if i == j:
                value += bound_upper.numerator * (common // bound_upper.denominator)
                value -= ROUNDING_MARGIN.numerator * (common // ROUNDING_MARGIN.denominator)
                if current[i]:
                    value -= tau_upper.numerator * (common // tau_upper.denominator)
            row.append(value)
        matrix.append(row)
    pivots, positive = bareiss_principal_pivots(matrix)
    if not positive:
        raise CertificateFailure("representative mask failed exact positive-definiteness")
    records = [{"start": start, "minimum_pivot": str(min(pivots)),
                "pivot_count": len(pivots)} for start in range(ORIENTATIONS)]
    return {"bound_upper": str(bound_upper), "tau_upper": str(tau_upper),
            "local_integer_scale": INTEGER_SCALE, "rounding_margin": str(ROUNDING_MARGIN),
            "matrix_error_inf_bound": str(error), "all_positive": True,
            "circulant_orbit": "all 96 masks are permutation-congruent to start 0",
            "representative_minimum_pivot": str(min(pivots)),
            "masks": records}


def run():
    local, normalization_difference, harmonics = local_data()
    q = prior.local_data()[1]
    radius_info = minimum_high_radius(prior.CUTOFF, *prior.SHIFT, q)
    radius_floor = prior.RADIUS_FLOOR
    tau = float(joint.tail_multiplier(radius_info["global_integer_radius"]))
    best, rows = mask_envelope(local, tau)
    certificate = exact_mask_certificate(local)
    uniform_gamma = 1 / prior.SLOPE_UPPER - prior.MU_UPPER * BOUND_UPPER
    local_eigenvalues = np.linalg.eigvalsh(local)
    prior_local, _, _, _ = prior.local_data()
    prior_best, _ = prior.mask_envelope(prior_local, tau)
    return {
        "format": "bressloff-angular-envelope-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "public_claim_level": "conditional operator diagnostic",
        "implementation_status": "96-channel continuous-aperture 64-mask high-block certificate",
        "q": q, "mu": prior.WIDER_MU, "slope_max": prior.WIDER_SLOPE_MAX,
        "shift": list(prior.SHIFT), "orientation_count": ORIENTATIONS,
        "comparison_orientation_count": 48, "low_cutoff": prior.CUTOFF,
        "high_radius": radius_info, "radius_floor": str(radius_floor),
        "tau": tau, "tau_upper": str(prior.TAU_UPPER),
        "mask_width": MASK_WIDTH, "mask_count": ORIENTATIONS,
        "local_eigenvalues": local_eigenvalues.tolist(),
        "normalization_check": {
            "independent_source": "scipy.integrate.quad(weight='cos', wvar=2*k) on [0, pi/2], explicit cosine DFT",
            "max_abs_difference": normalization_difference,
            "first_harmonic_normalization": "harmonic[1] = 1",
            "harmonic_count": len(harmonics),
            "tolerance": 1e-13,
            "passed": normalization_difference <= 1e-13},
        "mask_envelope": {"max": best, "all_rotations": rows},
        "uniform_certified_mask_bound": float(BOUND_UPPER),
        "uniform_mask_certificate": certificate,
        "fixed_shift_numerical_mask_eigenvalue": best["lambda_max"],
        "fixed_shift_numerical_mask_eigensolver": "numpy.linalg.eigvalsh; comparison only",
        "uniform_guaranteed_gamma_H": float(uniform_gamma),
        "uniform_guaranteed_gamma_H_fraction": str(uniform_gamma),
        "comparison_48": {
            "mask_width": prior.MASK_WIDTH,
            "fixed_shift_numerical_mask_eigenvalue": prior_best["lambda_max"],
            "uniform_certified_mask_bound": float(prior.BOUND_UPPER),
            "uniform_guaranteed_gamma_H": float(1 / prior.SLOPE_UPPER - prior.MU_UPPER * prior.BOUND_UPPER),
            "certificate_source": "reports/bressloff-tail-envelope.json"},
        "certified": True,
        "certification_scope": "all Bloch shifts in [-1/2,1/2]^2, continuous aperture, 96-channel physical local matrix, high block outside |i|,|j|<=99 only",
        "proof_record": "The continuous-aperture diagonal is a positive mixture of cyclic 64-of-96 masks. Convexity reduces the upper bound to those masks. The rational tail bound and outward-rounded integer Bareiss pivots certify every mask.",
        "translation_and_stability": "High-block margin only; no low-block, Schur-complement, translation-neutrality, or full stability claim.",
        "next_discriminating_step": "Bound the low block and its coupling to this certified high block with an interval or rational Schur-complement estimate.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
