"""Bounded endpoint check for the positive unequal path beyond X/Y=1.2."""
import argparse
import json
import os
import tempfile
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np
from scipy.signal import resample

import bressloff_connection as cn
import bressloff_triad as triad
from bressloff_oversample import Padded, b

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (1.20, 1.25, 1.35, 1.50, 1.80)
X_TARGETS = (0.035, 0.040, 0.045, 0.050, 0.055, 0.060, 0.070, 0.080, 0.090, 0.100)


def amplitudes(h, u):
    return h.waves.conj() @ u.ravel() / u.size


def interpolate_field(u, n):
    out = u
    for axis in (0, 1):
        out = resample(out, n, axis=axis)
    return out


def row(h, p, tangent=None):
    u, e = p.u, p.e
    a = amplitudes(h, u)
    p3 = Padded(h, 3 * h.n, e)
    p5 = Padded(h, 5 * h.n, e)
    out = triad.measure(h, u, e)
    out.update(
        ratio=float(2 * a[0].real / (a[1].real + a[2].real)),
        amplitudes_complex=[[float(z.real), float(z.imag)] for z in a],
        amplitude_magnitudes=[float(abs(z)) for z in a],
        product_complex=[float(np.prod(a).real), float(np.prod(a).imag)],
        product_magnitude=float(abs(np.prod(a))),
        product_phase=float(np.angle(np.prod(a))),
        residual_3n=float(np.max(abs(p3.rhs(u)))),
        residual_5n=float(np.max(abs(p5.rhs(u)))),
        tangent=None if tangent is None else [float(x) for x in tangent],
    )
    return out


def align_complex(reference, target):
    """Translation-align the two genuine complex wave triples by least squares."""
    # k3 = -k1-k2, so two phase differences determine the translation.
    d = np.angle(target[:2] / reference[:2])
    matrix = np.array([[1.0, 0.0], [0.0, 1.0]])
    shift = np.linalg.solve(matrix, d)
    predicted = np.exp(1j * np.array([shift[0], shift[1], -shift.sum()]))
    aligned = target / predicted
    return dict(translation_phase=[float(x) for x in shift],
                phase_residual=float(np.max(abs(np.angle(aligned / reference)))),
                magnitude_relative=float(np.linalg.norm(abs(aligned)-abs(reference)) /
                                         np.linalg.norm(abs(reference))))


def continue_positive(work):
    """Use connection.near for anchors, then continue with X prescribed."""
    cn.near(work, 19)
    h = b.Hexagon("even", 19, 48)
    path = []
    for u, e in cn.load_near(work, 19):
        x, y, z = h.waves.real @ u.ravel() / u.size
        path.append(cn.arc.Point(u, float(x), float((y + z) / 2), e))
    points = []
    for ratio in RATIOS:
        p = cn.through(h, path[-2], path[-1], np.array([1.0, -ratio]), 0.0)
        points.append(p)
        path.append(p)
    rows = []
    for i, p in enumerate(points):
        tangent = None
        if i:
            q = points[i - 1]
            tangent = np.array([(p.x-q.x)/(p.e-q.e), (p.y-q.y)/(p.e-q.e), 1.0])
        rows.append(row(h, p, tangent))
    xpoints = []
    for target in X_TARGETS:
        p = cn.through(h, path[-2], path[-1], np.array([1.0, 0.0]), target)
        xpoints.append(p)
        path.append(p)
    xrows = []
    for i, p in enumerate(xpoints):
        tangent = None
        if i:
            q = xpoints[i - 1]
            tangent = np.array([(p.x-q.x)/(p.e-q.e), (p.y-q.y)/(p.e-q.e), 1.0])
        xrows.append(row(h, p, tangent))

    # Refine an interior ratio extremum by one midpoint, if the secant trend turns.
    ratios = [r["ratio"] for r in xrows]
    turns = [i for i in range(1, len(ratios)-1)
             if (ratios[i]-ratios[i-1])*(ratios[i+1]-ratios[i]) < 0.0]
    refinements = []
    refinement_points = []
    for i in turns:
        left, right = xpoints[i-1], xpoints[i+1]
        target = 0.5*(left.x + right.x)
        p = cn.through(h, left, right, np.array([1.0, 0.0]), target)
        refinements.append(row(h, p, np.array([(p.x-left.x)/(p.e-left.e),
                                               (p.y-left.y)/(p.e-left.e), 1.0])))
        refinement_points.append(p)

    # Independent N25 solves bracket each detected turn with both neighbors,
    # and include the refined midpoint itself, plus the two endpoints.
    selected = [("low_endpoint", xpoints[0]),
                ("high_endpoint", xpoints[-1])]
    if turns:
        i = turns[0]
        selected = [("low_endpoint", xpoints[0]),
                    ("turn_left_neighbor", xpoints[i-1]),
                    ("turn_refined", refinement_points[0]),
                    ("turn_right_neighbor", xpoints[i+1]),
                    ("high_endpoint", xpoints[-1])]
    h25 = b.Hexagon("even", 25, 48)
    checks25 = []
    for source_kind, chosen in selected:
        guess = cn.arc.Point(interpolate_field(chosen.u, h25.n), chosen.x, chosen.y, chosen.e)
        p25 = cn.constrained(h25, guess, np.array([1.0, 0.0]), chosen.x)
        check = row(h25, p25)
        check["source_kind"] = source_kind
        check["source_x"] = float(chosen.x)
        check["alignment_to_n19"] = align_complex(amplitudes(h, chosen.u), amplitudes(h25, p25.u))
        check["alignment_metric"] = (
            "relative L2 difference of retained three-wave magnitudes after phase alignment; "
            "not a full-field distance"
        )
        checks25.append(check)
    return rows, xrows, refinements, checks25


def assemble(rows, xrows, refinements, checks25):
    return dict(
        format="bressloff-positive-extension-v1",
        model_family="bressloff_orientation_hypercolumn",
        source_key="bressloff-2001",
        source_url="https://doi.org/10.1098/rstb.2000.0769",
        implementation_status="positive stationary path endpoint diagnostic beyond connection ratio 1.2",
        public_claim_level="bounded finite-grid numerical investigation; no global connection claim",
        rights_status="generated summary metrics only", calibration_claim_allowed=False,
        kernel="finite", bias=0.01, kind="even", orientations=48,
        continuation_parameter="positive product path with prescribed X after ratio 1.8",
        ratios=list(RATIOS), x_targets=list(X_TARGETS), rows=rows, x_rows=xrows,
        ratio_turn_refinements=refinements, independent_n25=checks25,
        conclusion="The sampled positive arm is classified only by its measured continuation and spectral diagnostics; roll and switched-phase branches were not solved.",
        next_discriminating_step=(
            "Repeat the refined-turn bracket at N=31, including X=0.0625 and both neighbors, "
            "then use a shorter pseudo-arclength bracket before making any extremum claim."
        ),
        limits=["3N and 5N are finite oversampling checks, not continuum convergence.",
                "A failed continuation step would be inconclusive rather than branch exclusion.",
                "N25 checks cover the first and last higher-X points plus both neighbors and the midpoint of the detected ratio turn; they do not establish an exact or maximal branch extremum.",
                "alignment_to_n19.magnitude_relative is a retained three-wave magnitude comparison after phase alignment, not a full-field distance."],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="bressloff-positive-") as name:
        rows, xrows, refinements, checks25 = continue_positive(Path(name))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(assemble(rows, xrows, refinements, checks25), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
