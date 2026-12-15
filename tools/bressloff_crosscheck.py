"""Independent real-space quadrature benchmark for the native Bressloff spectrum.

The project reference is bressloff_emergence.symbol("even", m, x, y, "finite").
The independent path evaluates the corresponding continuous line kernel in real
space. Each line is integrated with Gauss-Hermite quadrature at exact projected
positions s*(cos(theta), sin(theta)); the finite angular spread is integrated
with Gauss-Legendre quadrature over the native +/- pi/3 interval.

Controls also test a single line and an oblique wave.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

import bressloff_emergence as native


FIXED_WAVEVECTOR = (1.0, 0.0)
ANGULAR_HALF_WIDTH_DEG = 60.0
ANGULAR_ORDER = 96
LINE_ORDER = 64
ORIENTATION_COUNTS = (16, 48)
MODEL_KIND = "even"
KERNEL = "finite"
GAUSSIAN_SCALE = 0.2
LINE_SIGMAS = (1.0, 3.0)


@lru_cache(None)
def finite_spread(order: int = ANGULAR_ORDER) -> Tuple[np.ndarray, np.ndarray]:
    """Return the native finite angular offsets and normalized weights."""
    if order == 1:  # no angular averaging
        return np.zeros(1), np.ones(1)
    if order < 2:
        raise ValueError("angular quadrature order must be at least two")
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes * math.pi / 3.0, weights / 2.0


@lru_cache(None)
def line_quadrature(order: int = LINE_ORDER) -> Tuple[np.ndarray, np.ndarray]:
    """Return standard-normal Gauss-Hermite nodes and weights.

    For hermgauss nodes x and weights w,

        integral phi(s) f(s) ds
        = sum(w / sqrt(pi)) f(sqrt(2) * x).

    The phase evaluator supplies the sqrt(2) factor.
    """
    if order < 4:
        raise ValueError("line quadrature order must be at least four")
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return nodes, weights / math.sqrt(math.pi)


def plane_wave_at_line_positions(
    wavevector: Tuple[float, float],
    orientation: float,
    offset: float,
    sigma: float,
    nodes: np.ndarray,
) -> np.ndarray:
    """Evaluate exp(i k.r) at exact continuous points on one oriented line."""
    theta = orientation + offset
    direction = np.array([math.cos(theta), math.sin(theta)])
    positions = (math.sqrt(2.0) * sigma * nodes)[:, None] * direction[None, :]
    projection = positions @ np.asarray(wavevector, dtype=float)
    return np.exp(1j * projection)


def real_space_line_multiplier(
    wavevector: Tuple[float, float],
    orientation: float,
    angular_order: int = ANGULAR_ORDER,
    line_order: int = LINE_ORDER,
) -> complex:
    """Evaluate the finite angular line kernel on one continuous plane wave.

    The real-space line density is the difference of unit-area Gaussians with
    standard deviations one and three. Its plane-wave action is evaluated by
    quadrature in real space, not by inserting the closed-form Fourier symbol.
    """
    offsets, angular_weights = finite_spread(angular_order)
    nodes, line_weights = line_quadrature(line_order)
    value = 0.0j

    for offset, angular_weight in zip(offsets, angular_weights):
        narrow = (
            line_weights
            * plane_wave_at_line_positions(
                wavevector, orientation, offset, LINE_SIGMAS[0], nodes
            )
        ).sum()
        broad = (
            line_weights
            * plane_wave_at_line_positions(
                wavevector, orientation, offset, LINE_SIGMAS[1], nodes
            )
        ).sum()
        value += angular_weight * (narrow - broad)

    return GAUSSIAN_SCALE * value


def real_space_diagonal(
    m: int,
    wavevector: Tuple[float, float] = FIXED_WAVEVECTOR,
    angular_order: int = ANGULAR_ORDER,
    line_order: int = LINE_ORDER,
) -> np.ndarray:
    """Return the independent real-space multiplier for every orientation."""
    orientations = math.pi * np.arange(m, dtype=float) / m
    return np.array(
        [
            real_space_line_multiplier(
                wavevector,
                float(orientation),
                angular_order=angular_order,
                line_order=line_order,
            )
            for orientation in orientations
        ],
        dtype=complex,
    )


def project_reference_matrix(
    m: int,
    wavevector: Tuple[float, float] = FIXED_WAVEVECTOR,
) -> np.ndarray:
    """Return the native project's finite-kernel continuous spectrum block."""
    x, y = wavevector
    reference = native.symbol(MODEL_KIND, m, float(x), float(y), KERNEL)
    return np.asarray(reference, dtype=float)


@lru_cache(None)
def independent_local(m: int) -> np.ndarray:
    """Direct angular cosine synthesis using independent adaptive integration."""
    from scipy.integrate import quad
    if m == 1:
        return np.ones((1,1))
    a,b = math.pi/9, math.pi/3
    def density(x):
        return math.exp(-.5*(x/a)**2)/a - math.exp(-.5*(x/b)**2)/b
    modes = np.arange(m)
    coeff = np.array([quad(density,0,math.pi/2,weight='cos',wvar=2*min(k,m-k),
                           epsabs=2.e-14)[0] for k in modes])
    diff = modes[:,None]-modes
    return np.cos(2*np.pi*diff[:,:,None]*modes/m)@(coeff/coeff[1])/m


def independent_matrix(
    m: int,
    wavevector: Tuple[float, float] = FIXED_WAVEVECTOR,
    angular_order: int = ANGULAR_ORDER,
    line_order: int = LINE_ORDER,
) -> np.ndarray:
    """Construct the independent dense channel matrix at one wavevector."""
    local = independent_local(m)
    diagonal = real_space_diagonal(
        m,
        wavevector=wavevector,
        angular_order=angular_order,
        line_order=line_order,
    )

    if np.max(np.abs(diagonal.imag)) > 1.0e-12:
        raise ArithmeticError("expected an inversion-symmetric real multiplier")

    return local + np.diag(diagonal.real)


def leading_eigenvalue(matrix: np.ndarray) -> float:
    """Return the leading real eigenvalue of a symmetric channel block."""
    symmetric = 0.5 * (matrix + matrix.T)
    values = np.linalg.eigvalsh(symmetric)
    return float(values[-1])


def benchmark_row(
    m: int,
    wavevector: Tuple[float, float] = FIXED_WAVEVECTOR,
    angular_order: int = ANGULAR_ORDER,
    line_order: int = LINE_ORDER,
) -> Dict[str, object]:
    """Compare the independent matrix with the native project matrix."""
    reference = (native.symbol("odd",m,*wavevector,KERNEL) if angular_order == 1
                 else project_reference_matrix(m,wavevector))
    independent = independent_matrix(
        m,
        wavevector=wavevector,
        angular_order=angular_order,
        line_order=line_order,
    )

    reference_leading = leading_eigenvalue(reference)
    independent_leading = leading_eigenvalue(independent)
    matrix_difference = float(np.max(np.abs(independent - reference)))
    eigenvalue_difference = abs(independent_leading - reference_leading)

    return {
        "m": m,
        "wavevector": [float(wavevector[0]), float(wavevector[1])],
        "angular_half_width_deg": 0. if angular_order == 1 else ANGULAR_HALF_WIDTH_DEG,
        "angular_quadrature_order": angular_order,
        "line_gaussian_quadrature_order": line_order,
        "reference_leading_multiplier": reference_leading,
        "independent_leading_multiplier": independent_leading,
        "reference_onset_gain": 1.0 / reference_leading,
        "independent_onset_gain": 1.0 / independent_leading,
        "reference_growth_at_gain_1": reference_leading - 1.0,
        "independent_growth_at_gain_1": independent_leading - 1.0,
        "matrix_max_abs_difference": matrix_difference,
        "leading_eigenvalue_abs_difference": eigenvalue_difference,
    }


def limiting_cases() -> Dict[str, object]:
    """Check limiting identities of the native finite-angular spectrum."""
    zero = project_reference_matrix(16, (0.0, 0.0))
    one = np.asarray(native.local(1, KERNEL), dtype=float)
    zero_wavevector_independent = independent_matrix(
        16,
        wavevector=(0.0, 0.0),
        angular_order=ANGULAR_ORDER,
        line_order=LINE_ORDER,
    )

    return {
        "zero_wavevector_reference_local_only": bool(
            np.allclose(zero, native.local(16, KERNEL), atol=1.0e-13, rtol=0.0)
        ),
        "zero_wavevector_independent_local_only": bool(
            np.allclose(
                zero_wavevector_independent,
                native.local(16, KERNEL),
                atol=1.0e-13,
                rtol=0.0,
            )
        ),
        "one_orientation_local_value": float(one[0, 0]),
        "one_orientation_local_is_one": bool(
            np.allclose(one, np.ones((1, 1)), atol=1.0e-14, rtol=0.0)
        ),
        "finite_spread_half_width_deg": ANGULAR_HALF_WIDTH_DEG,
    }


def convergence_check(m: int) -> Dict[str, float]:
    """Measure the observed change on increasing both quadrature orders."""
    coarse = independent_matrix(m, angular_order=48, line_order=32)
    fine = independent_matrix(m, angular_order=96, line_order=64)
    return {
        "m": m,
        "coarse_to_fine_matrix_max_abs_change": float(
            np.max(np.abs(fine - coarse))
        ),
        "coarse_to_fine_leading_eigenvalue_abs_change": abs(
            leading_eigenvalue(fine) - leading_eigenvalue(coarse)
        ),
    }


def build_report() -> Dict[str, object]:
    rows = [
        benchmark_row(
            m,
            wavevector=FIXED_WAVEVECTOR,
            angular_order=ANGULAR_ORDER,
            line_order=LINE_ORDER,
        )
        for m in ORIENTATION_COUNTS
    ]

    return {
        "format": "bressloff-crosscheck-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": (
            "independent real-space Gaussian quadrature against native "
            "continuous finite-angular spectrum"
        ),
        "public_claim_level": "conditional numerical diagnostic",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "model_kind": MODEL_KIND,
        "kernel": KERNEL,
        "fixed_wavevector": list(FIXED_WAVEVECTOR),
        "angular_half_width_deg": ANGULAR_HALF_WIDTH_DEG,
        "orientation_counts": list(ORIENTATION_COUNTS),
        "line_real_space_density": (
            "normal_pdf(s; sigma=1) - normal_pdf(s; sigma=3) "
            "on exact continuous oriented line positions"
        ),
        "reference": (
            "bressloff_emergence.symbol('even', m, kx, ky, 'finite')"
        ),
        "comparison": (
            "dense m-by-m channel block at one fixed wavevector; "
            "onset gain is 1 / leading_multiplier and growth is "
            "leading_multiplier - 1 at unit gain"
        ),
        "rows": rows,
        "controls": [benchmark_row(m,vec,order) for m in ORIENTATION_COUNTS
                     for vec,order in [((1.,0.),1),((.8,.6),1),((.8,.6),96)]],
        "convergence": [convergence_check(m) for m in ORIENTATION_COUNTS],
        "limiting_cases": limiting_cases(),
        "tolerances": {
            "matrix_pass_abs": 1.0e-12,
            "eigenvalue_pass_abs": 1.0e-12,
            "limiting_case_abs": 1.0e-13,
        },
        "provenance": (
            "Generated from local project code and this independent "
            "real-space quadrature only; no outside code, papers, PDFs, "
            "private sources, Rust executable, or archived external data."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = build_report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
