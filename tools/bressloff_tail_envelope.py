"""Certified continuous-aperture high-block envelope for Figure 38.

The exterior lattice is reduced to a positive mixture of 32-consecutive
orientation masks.  The mask maximum is a finite Hermitian calculation; the
separate ray values are diagnostics only.
"""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

import bressloff_bandwidth as bandwidth
import bressloff_joint as joint
from bressloff_tail_control import minimum_high_radius

SHIFT = (0.009003755154396532, 0.004017676080134898)
CUTOFF = 99
ORIENTATIONS = 48
MASK_WIDTH = 32
WIDER_MU = 0.9953930048807454
WIDER_SLOPE_MAX = 1.000100010001
Q_FLOOR = Fraction(1003601, 1000000)
SQRT3_FLOOR = Fraction(433, 250)
RADIUS_FLOOR = Q_FLOOR * SQRT3_FLOOR * Fraction(199, 4)
TAU_UPPER = Fraction(18534, 10000000)
MU_UPPER = Fraction(9953931, 10000000)
SLOPE_UPPER = Fraction(10001001, 10000000)
INTEGER_SCALE = 10**15
ROUNDING_MARGIN = Fraction(1, 100000000)
BOUND_UPPER = Fraction(1001494, 1000000)
LOCAL_INPUT_ASYMMETRY_INF = Fraction(0)


class CertificateFailure(ValueError):
    pass


def local_data():
    """Use the small model object: local data are independent of spatial N."""
    h = bandwidth.b.Hexagon("even", 11, ORIENTATIONS)
    report = json.loads((Path(__file__).resolve().parents[1] / "reports" /
                         "bressloff-wider.json").read_text(encoding="utf-8"))
    if report["q"] != h.c["critical_q"] or report["mu"] != WIDER_MU:
        raise CertificateFailure("local model disagrees with WIDER q or mu")
    maxima = {row["rate"]["slopes"]["maximum"] for row in report["rows"]}
    if not maxima or max(maxima) > float(SLOPE_UPPER) or report["m"] != ORIENTATIONS:
        raise CertificateFailure("local model disagrees with WIDER slope or channel count")
    global LOCAL_INPUT_ASYMMETRY_INF
    raw_local = h.local.copy()
    # The model matrix is mathematically symmetric; retain a verified
    # symmetrization so exact integer input is possible.
    if not np.isfinite(raw_local).all():
        raise CertificateFailure("local matrix contains non-finite stored floats")
    raw_asymmetry = float(np.max(np.abs(raw_local - raw_local.T)))
    LOCAL_INPUT_ASYMMETRY_INF = Fraction(str(np.nextafter(raw_asymmetry, np.inf)))
    return (raw_local + raw_local.T) / 2.0, float(h.c["critical_q"]), WIDER_MU, WIDER_SLOPE_MAX


def analytic_constant_checks(q):
    """Guard every rational relaxation used by the uniform certificate."""
    if not (Q_FLOOR > 0 and float(Q_FLOOR) < q):
        raise CertificateFailure("invalid conservative q floor")
    if not (SQRT3_FLOOR > 0 and SQRT3_FLOOR * SQRT3_FLOOR < 3):
        raise CertificateFailure("invalid sqrt(3) floor")
    if RADIUS_FLOOR != Q_FLOOR * SQRT3_FLOOR * Fraction(199, 4):
        raise CertificateFailure("radius floor formula changed")
    if not (TAU_UPPER > 0 and MU_UPPER > 0 and SLOPE_UPPER > 0):
        raise CertificateFailure("nonpositive rational model constant")
    # pi > 3.14159 and (7979/10000)^2 > 2/(3.14159).
    pi_floor = Fraction(314159, 100000)
    sqrt_2_over_pi_upper = Fraction(7979, 10000)
    if not (sqrt_2_over_pi_upper * sqrt_2_over_pi_upper > 2 / pi_floor):
        raise CertificateFailure("invalid sqrt(2/pi) upper bound")
    denominator_floor = Fraction(86105, 1000)
    if not (denominator_floor * denominator_floor < RADIUS_FLOOR * RADIUS_FLOOR - 64):
        raise CertificateFailure("invalid denominator square root floor")
    # A finite Taylor lower sum proves e^32 > 5e13, hence e^-32 < 2e-14.
    taylor = Fraction(0)
    term = Fraction(1)
    for k in range(61):
        if k:
            term *= Fraction(32, k)
        taylor += term
    if not taylor > Fraction(5 * 10**13):
        raise CertificateFailure("Taylor lower bound did not prove e^32 > 5e13")
    analytic_upper = Fraction(1, 5) * sqrt_2_over_pi_upper / denominator_floor + Fraction(3, 10) * Fraction(2, 10**14)
    if not analytic_upper < TAU_UPPER:
        raise CertificateFailure("analytic tau upper bound lacks margin")
    return {"pi_floor": str(pi_floor), "sqrt_2_over_pi_upper": str(sqrt_2_over_pi_upper),
            "denominator_floor": str(denominator_floor), "taylor_terms": 61,
            "exp32_lower": str(taylor), "exp_tail_upper": "2/10^14",
            "analytic_tau_upper": str(analytic_upper),
            "analytic_tau_upper_float": float(analytic_upper),
            "tau_safety_margin": float(TAU_UPPER - analytic_upper)}


def mask(start):
    if not 0 <= start < ORIENTATIONS:
        raise ValueError("mask start must be an orientation index")
    out = np.zeros(ORIENTATIONS)
    out[(start + np.arange(MASK_WIDTH)) % ORIENTATIONS] = 1.0
    return out


def mask_envelope(local, tau):
    """Maximise local + tau*mask over all cyclic 32-ray masks."""
    rows = []
    for start in range(ORIENTATIONS):
        current = mask(start)
        rows.append({"start": start, "mask": current.tolist(),
                     "lambda_max": float(np.linalg.eigvalsh(
                         local + tau * np.diag(current))[-1])})
    return max(rows, key=lambda row: row["lambda_max"]), rows


def bareiss_principal_pivots(matrix):
    """Fraction-free leading pivots; positivity certifies SPD by Sylvester."""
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


def exact_mask_certificate(local, tau_upper=TAU_UPPER, bound_upper=BOUND_UPPER):
    """Certify every mask after outward rounding/loading using integer pivots."""
    if tau_upper <= 0 or bound_upper <= 0:
        raise CertificateFailure("certificate inputs must be positive")
    if not np.isfinite(local).all():
        raise CertificateFailure("local matrix contains non-finite stored floats")
    asymmetry = float(np.max(np.abs(local - local.T)))
    asymmetry_upper = Fraction(str(np.nextafter(asymmetry, np.inf)))
    symmetric_local = (local + local.T) / 2.0
    local_int = np.rint(symmetric_local * INTEGER_SCALE).astype(object)
    local_int = [[int(local_int[i, j]) for j in range(ORIENTATIONS)]
                 for i in range(ORIENTATIONS)]
    if any(local_int[i][j] != local_int[j][i]
           for i in range(ORIENTATIONS) for j in range(ORIENTATIONS)):
        raise CertificateFailure("rounded local matrix is not exactly symmetric")
    input_asymmetry_upper = max(LOCAL_INPUT_ASYMMETRY_INF, asymmetry_upper)
    matrix_error_inf_bound = (ORIENTATIONS * input_asymmetry_upper / 2
                              + Fraction(ORIENTATIONS, 2 * INTEGER_SCALE))
    if matrix_error_inf_bound > ROUNDING_MARGIN:
        raise CertificateFailure("diagonal loading does not cover local rounding error")
    # One common integer scale makes the rational comparison exact.
    common = INTEGER_SCALE * tau_upper.denominator * bound_upper.denominator * ROUNDING_MARGIN.denominator
    pivots_by_mask = []
    for start in range(ORIENTATIONS):
        current = mask(start)
        matrix = []
        for i in range(ORIENTATIONS):
            row = []
            for j in range(ORIENTATIONS):
                value = -local_int[i][j] * (common // INTEGER_SCALE)
                if i == j:
                    value += bound_upper.numerator * (common // bound_upper.denominator)
                    value -= ROUNDING_MARGIN.numerator * (common // ROUNDING_MARGIN.denominator)
                if i == j and current[i]:
                    value -= tau_upper.numerator * (common // tau_upper.denominator)
                row.append(value)
            matrix.append(row)
        pivots, positive = bareiss_principal_pivots(matrix)
        if not positive:
            raise CertificateFailure(f"mask {start} failed exact positive-definiteness")
        pivots_by_mask.append({"start": start, "minimum_pivot": str(min(pivots)),
                               "pivot_count": len(pivots)})
    return {"bound_upper": str(bound_upper), "tau_upper": str(tau_upper),
            "local_integer_scale": INTEGER_SCALE,
            "rounding_margin": str(ROUNDING_MARGIN),
            "matrix_error_inf_bound": str(matrix_error_inf_bound),
            "input_asymmetry_inf": str(input_asymmetry_upper),
            "common_integer_scale": str(common),
            "all_positive": True, "masks": pivots_by_mask}


def ray_symbol(radius, angle, order=1024, nodes_weights=None):
    """Native continuous-aperture diagonal at one physical ray."""
    nodes, weights = nodes_weights or roots_legendre(order)
    phi = np.pi * (np.arange(ORIENTATIONS)[:, None] / ORIENTATIONS + nodes / 3.0)
    t = radius * np.cos(angle - phi)
    return 0.1 * ((np.exp(-0.5 * t * t) - np.exp(-4.5 * t * t)) @ weights)


def adaptive_ray_symbol(radius, angle):
    """Independent adaptive reference; useful where fixed 192 nodes miss peaks."""
    values = []
    for centre in np.pi * np.arange(ORIENTATIONS) / ORIENTATIONS:
        value = quad(lambda x: 0.1 * (
            np.exp(-0.5 * (radius * np.cos(angle - centre - np.pi * x / 3.0)) ** 2)
            - np.exp(-4.5 * (radius * np.cos(angle - centre - np.pi * x / 3.0)) ** 2)),
            -1.0, 1.0, epsabs=2e-13, epsrel=2e-13, limit=200)[0]
        values.append(value)
    return np.asarray(values)


def sampled_witness(local, radius, angle_count=361, order=2048):
    angles = np.linspace(0.0, np.pi / 3.0, angle_count, endpoint=False)
    nodes_weights = roots_legendre(order)
    values = []
    diagonals = []
    for angle in angles:
        diagonal = ray_symbol(radius, float(angle), order, nodes_weights)
        values.append(float(np.linalg.eigvalsh(local + np.diag(diagonal))[-1]))
        diagonals.append(diagonal)
    index = int(np.argmax(values))
    return float(values[index]), float(angles[index]), np.asarray(diagonals[index])


def run(angle_count=361, order=2048):
    local, q, mu, slope_max = local_data()
    analytic_checks = analytic_constant_checks(q)
    radius_info = minimum_high_radius(CUTOFF, *SHIFT, q)
    radius = radius_info["global_integer_radius"]
    tau = float(joint.tail_multiplier(radius))
    best_mask, all_masks = mask_envelope(local, tau)
    uniform_tau = float(TAU_UPPER)
    uniform_bound = float(BOUND_UPPER)
    exact_certificate = exact_mask_certificate(local)

    sampled_value, sampled_angle, sampled_diagonal = sampled_witness(
        local, radius, angle_count, order)
    convergence = {}
    for quadrature_order in (192, 768, 2048):
        diagonal = ray_symbol(radius, sampled_angle, quadrature_order)
        convergence[str(quadrature_order)] = {
            "lambda_max": float(np.linalg.eigvalsh(local + np.diag(diagonal))[-1]),
            "max_diagonal": float(diagonal.max()),
        }
    adaptive = adaptive_ray_symbol(radius, sampled_angle)
    adaptive_value = float(np.linalg.eigvalsh(local + np.diag(adaptive))[-1])
    scalar_bound = float(np.linalg.eigvalsh(local)[-1] + tau)
    gamma_mask = float(1.0 / slope_max - mu * best_mask["lambda_max"])
    gamma_scalar = float(1.0 / slope_max - mu * scalar_bound)
    uniform_gamma = float(1.0 / SLOPE_UPPER - MU_UPPER * BOUND_UPPER)
    uniform_gamma_fraction = 1 / SLOPE_UPPER - MU_UPPER * BOUND_UPPER
    uniform_radius = float(RADIUS_FLOOR)
    uniform_tau_check = float(joint.tail_multiplier(uniform_radius))
    return {
        "format": "bressloff-tail-envelope-v3",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "source_url": "https://doi.org/10.1098/rstb.2000.0769",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "public_claim_level": "conditional operator diagnostic",
        "implementation_status": "continuous-aperture 32-mask convexity bound with adaptive witness check",
        "q": q, "mu": mu, "slope_max": slope_max, "shift": list(SHIFT),
        "uniform_bloch_shift": {"shift_box": [[-0.5, 0.5], [-0.5, 0.5]],
            "q_floor": str(Q_FLOOR), "q_floor_float": float(Q_FLOOR),
            "q_floor_below_wider": q > float(Q_FLOOR),
            "sqrt3_floor": str(SQRT3_FLOOR), "radius_floor": str(RADIUS_FLOOR),
            "radius_floor_float": uniform_radius,
            "radius_formula": "q_floor * (sqrt3_floor/2) * 99.5",
            "tau_upper": str(TAU_UPPER), "tau_upper_float": uniform_tau,
            "tau_at_radius_floor": uniform_tau_check,
            "tau_safety_margin": uniform_tau - uniform_tau_check,
            "mu_upper": str(MU_UPPER), "slope_upper": str(SLOPE_UPPER)},
        "analytic_constant_checks": analytic_checks,
        "orientation_count": ORIENTATIONS, "low_cutoff": CUTOFF,
        "high_radius": radius_info,
        "local_eigenvalues": np.linalg.eigvalsh(local).tolist(),
        "tau": tau,
        "mask_width": MASK_WIDTH,
        "mask_envelope": {"max": best_mask, "all_rotations": all_masks},
        "uniform_mask_bound": uniform_bound,
        "uniform_mask_certificate": exact_certificate,
        "prior_scalar_bound": scalar_bound,
        "fixed_shift_numerical_mask_eigenvalue": best_mask["lambda_max"],
        "fixed_shift_numerical_mask_eigensolver": "numpy.linalg.eigvalsh; comparison only",
        "uniform_certified_mask_bound": uniform_bound,
        "guaranteed_gamma_H": gamma_mask,
        "uniform_guaranteed_gamma_H": uniform_gamma,
        "uniform_guaranteed_gamma_H_fraction": str(uniform_gamma_fraction),
        "scalar_gamma_H_for_comparison": gamma_scalar,
        "sampled_witness": {
            "radius": radius, "angle": sampled_angle,
            "lambda_max": sampled_value,
            "diagonal": sampled_diagonal.tolist(),
            "quadrature_convergence": convergence,
            "adaptive_lambda_max": adaptive_value,
            "adaptive_max_diagonal": float(adaptive.max()),
            "adaptive_minus_2048": float(adaptive_value - convergence["2048"]["lambda_max"]),
        },
        "certified": True,
        "certification_scope": "uniform s1,s2 in [-1/2,1/2], stored 48-channel local matrix rounded at 1e-15, continuous aperture, uniform high block only; exact integer Bareiss pivots after outward diagonal loading",
        "proof_record": "Completing the shifted quadratic square gives radius >= q*sqrt(3)/2*99.5. Rational q and sqrt(3) floors give the stored radius floor. Nonnegative aperture integrands give a positive mixture of cyclic masks with exactly 32 consecutive ones; tau_upper bounds the mixture mass. Convexity gives the mask bound. The integer certificate proves BOUND_UPPER after local rounding and ROUNDING_MARGIN loading.",
        "translation_and_stability": "nonzero shifted high-block bound only; zero-shift translation neutrality and global stability are not asserted",
        "next_discriminating_step": "Obtain an independently certified interval eigensolver bound for the 48 finite mask matrices if a machine-checkable rounding guarantee is required; then combine with a positive low-block margin.",
        "sampling": {"angle_count": angle_count, "witness_legendre_order": order,
                     "adaptive_epsabs": 2e-13, "adaptive_epsrel": 2e-13},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--angles", type=int, default=361)
    parser.add_argument("--order", type=int, default=2048)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(run(args.angles, args.order), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
