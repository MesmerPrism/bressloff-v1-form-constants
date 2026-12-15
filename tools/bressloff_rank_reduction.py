"""A finite-rank reduction for the exact axial and aperture integrals."""
import argparse
from fractions import Fraction as F
from functools import lru_cache
import json
from math import factorial
from pathlib import Path


PI_LO, PI_HI = F("3.14159265"), F("3.14159266")
ROOT3_LO, ROOT3_HI = F("1.73205"), F("1.73206")
MU, BETA, FLOOR = F(".995394"), F(".664"), F(".9999")
GAP = F(".00005")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def atan_bounds(d):
    # Alternating sums for arctan(1/d).
    terms = [F((-1)**k, (2*k+1)*d**(2*k+1)) for k in range(13)]
    return sum(terms[:-1]), sum(terms)


def constants():
    a, b = atan_bounds(5)
    c, d = atan_bounds(239)
    require(PI_LO < 16*a - 4*d < 16*b - 4*c < PI_HI, "Machin bounds")
    require(ROOT3_LO**2 < 3 < ROOT3_HI**2, "root bounds")
    require(F(".7979")**2 > 2/PI_LO, "Gaussian mass")
    require(sum(F(32**j, factorial(j)) for j in range(61)) > 5*10**13, "exp tail")
    # Convex secant on [0, 0.16].
    require((1+F(".58")*F(".16"))**2*F(".84") > 1, "Jacobian bound")


def local_coefficient(k):
    # t = 2 theta/pi, t in [0,1]. Integrate polynomial products exactly.
    gaussian = [(9*F(-81,8)**i - 3*F(-9,8)**i)/factorial(i) for i in range(61)]
    cosine = [(-1)**j*(PI_LO*k)**(2*j)/factorial(2*j) for j in range(31)]
    approx = sum(c*sum(g/(2*(i+j)+1) for i,g in enumerate(gaussian))
                 for j,c in enumerate(cosine))
    ge = 12*F(81,8)**61/factorial(61)
    ce = (PI_LO*k)**61/factorial(61)
    err = ge*(1+ce) + 12*(ce + k*(PI_HI-PI_LO))
    return approx-err, approx+err


@lru_cache(maxsize=1)
def local_bounds():
    constants()
    vals = [local_coefficient(k) for k in range(4)]
    lo, hi = vals[1]
    require(lo > F("1.51"), "angular normalization")
    require(12/(4*PI_LO*lo) < F(".633"), "integration by parts")
    result = []
    for k,(a,b) in enumerate(vals):
        if k == 1:
            result.append((F(1), F(1)))
        else:
            require(0 < a <= b < BETA*lo, "low harmonic bound")
            result.append((a/hi,b/lo))
    return result


def tail(radius):
    require(radius >= 20, "wave radius below analytic range")
    return F(".2")*F(".7979")/radius*(1+F(".58")*F(13,9)/radius**2)+F(".3")*F(2,10**14)


def mask_bounds():
    # m*sin(2*pi/m) >= 2*pi - (2*pi)^3/(6*m^2).
    lower = ROOT3_LO/(4*PI_HI)
    upper = ROOT3_HI/(2*(2*PI_LO-(2*PI_HI)**3/(6*48**2)))
    require(F(".137") < lower and upper < F(".139"), "mask oscillation")
    require(F(2,3)+upper < F(".805"), "two-harmonic restriction")
    require(PI_HI/96 < F(".033"), "half a grid interval")
    # The Jacobian multiplier never exceeds 1.1 on the inner window.
    window = F(2,3)-F(".137")
    angular = 8*F(".139")*(F(3,2)*F("1.1")*F(13,9)/20**2 + 3*F(".033")**2)
    require(window + angular < F(".541"), "one-harmonic restriction")
    return (lower,upper)


def block(radius, projection):
    tau = tail(radius)
    # Outside the central window use the full mask bound, without a cos weight.
    lateral = projection*tau + F(".3")*F(2,10**14)
    a = FLOOR-MU*(1+lateral)
    b = FLOOR-MU*(BETA+tau)
    cross = MU*tau/2
    determinant = (a-GAP)*(b-GAP)-cross**2
    require(a > GAP and b > GAP and determinant > 0, "block is not coercive")
    return dict(radius=radius, mass_upper=float(tau), first_harmonic_upper=float(lateral),
                diagonal_lower=[float(a),float(b)], cross_upper=float(cross),
                shifted_determinant_lower=float(determinant))


def disk_limit(radius):
    # Triangular lattice Voronoi hexagons in units of q.
    return int(PI_HI*(F(radius)/F("1.0036")+1/ROOT3_LO)**2*2/ROOT3_LO)


def run():
    bounds = local_bounds()
    lo,hi = mask_bounds()
    inner = FLOOR-MU*(BETA+F(".2"))
    require(inner > GAP, "inner complementary angular space")
    # One retained direction in the outer disk plus another in the inner.
    counts = [disk_limit(r) for r in (20,29)]
    return dict(format="bressloff-rank-reduction-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", rights_status="generated summary metrics only",
                implementation_status="rational bounds for the complementary compression",
                public_claim_level="conditional analytic rank bound per shift",
                calibration_claim_allowed=False, stability_claim_allowed=False,
                mu_upper=float(MU), q_lower=1.0036, bias=.01, inverse_slope_floor=float(FLOOR),
                local_normalized_intervals=[[float(a),float(b)] for a,b in bounds],
                absolute_harmonic_bound_from_four=.633, mask_amplitude_interval=[float(lo),float(hi)],
                inner_complement_margin=float(inner), uniform_margin=float(GAP),
                blocks=[block(20,F(".541")),block(29,F(".805"))],
                disk_upper_counts=counts, dimension_limit=sum(counts),
                scope="Every shift separately. Exact aperture integral. Ideal axial Fourier operator or its degree-truncated axial grids with M>=48 divisible by three.",
                limits=["No sign assertion on the finite Schur complement.",
                        "No stationary root or floating-point implementation error certificate."],
                reproducible_cli="python tools/bressloff_rank_reduction.py --out replay/rank-reduction.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    report = run()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
