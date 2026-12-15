# Figure 38 · A smaller space for the remaining stability test

**At most 4,676 complex directions per Bloch shift** need a coupled
sign test in the ideal axial model below. This improves the
[earlier count of 12,030](BRESSLOFF_JOINT.md). It gives an upper bound
on the dimension of the nonnegative growth subspace, without deciding
how many such directions exist. The [calculation](../reports/bressloff-rank-reduction.json)
checks the inequalities with rational arithmetic. The decimals in the
report are for display.

The result applies to the ideal operator underlying the Python stability
studies. The separate Rust simulator has its own discretization and
parameter conventions. No equivalence to that runtime is assumed.

Assume the 120° lattice, q ≥ 1.0036, 0 < μ ≤ 0.995394, bias 0.01,
the exact aperture integral of width 2π/3 and the normalized local
operator specified below. Assume a bounded stationary field with positive
slope operator S and bounded inverse. The argument applies to a continuum
of axial angles and to the spectral discretization with M ≥ 48 equally
spaced axial angles, M divisible by three. In the discrete case the
local eigenvalues are the exact Fourier multipliers at the represented
signed harmonics. This does not certify particular quadrature or rounding
errors, or establish that a stationary field exists in the limit.

## Split by wave radius and axial harmonic

Write C = S⁻¹ − μD in response variables. Positive C means decay.
The slope ceiling gives S⁻¹ ≥ 0.9999 I, including for a positive
compression of the slope. The connectivity D is block diagonal in
spatial Fourier coordinates. At each shifted wave radius r it is the
sum of the axial local operator and a nonnegative lateral multiplier B.

Let P denote the first angular harmonic pair. Relative to the angle θ₀
perpendicular to the wave vector, its basis functions are proportional
to cos(2(θ−θ₀)) and sin(2(θ−θ₀)). Use the following exceptional subspace E.

| Radius | Directions retained for the Schur test | Directions controlled here |
|---|---|---|
| r < 20 | both first harmonics | all other harmonics |
| 20 ≤ r < 29 | sine only | cosine and all other harmonics together |
| r ≥ 29 | none | full angular block |

At r = 0 choose any basis for P. On E⊥ the compression of C is at
least 0.00005 I. This is a form bound. The slope can mix E with E⊥.
An exact sign decision would require the Schur complement on E,
including that coupling. For the linearization conjugated into
self-adjoint form, I − μ S¹ᐟ² D S¹ᐟ² = S¹ᐟ² C S¹ᐟ², so the bound
on the dimension of the nonpositive subspace transfers by congruence.

## Local spectrum

With t = 2θ/π the unnormalized harmonic coefficient is

    a_k = ∫₀¹ [9 exp(−81t²/8) − 3 exp(−9t²/8)] cos(πkt) dt.

Normalize by a₁ > 1.51. For k = 0 through 3 the script integrates
the product of the Taylor polynomials through degree 60 in each
function's argument. On the nonnegative exponential argument the
remainder is bounded by the first omitted absolute term. For cosine
use the degree-60 Taylor bound and add k times the width of the π
interval. The product error also includes the product of the two bounds.
The π bracket follows from the alternating series in Machin's identity.
For k ≥ 4, integration by parts on each monotone Gaussian gives
|a_k| ≤ 12/(πk). Thus the first harmonic pair has eigenvalue 1 and
the local operator on its orthogonal complement is bounded above by 0.664.
At r < 20 use B ≤ 0.2 I, giving a margin of at least 0.139879584 there
on the complementary harmonics.

## Lateral mass and angular masks

Write G(x) = exp(−x²/2) − exp(−9x²/2). Each aperture samples part of
one axial period of G(r sin δ) with density 0.3/π. Here δ is the offset
from θ₀. Enlarge to the full period to bound the mass. For |x| ≤ 8
substitute x = r sin δ. Since x²/r² ≤ 0.16, convexity and the secant
bound give (1 − x²/r²)⁻¹ᐟ² ≤ 1 + 0.58 x²/r² ≤ 1.1. Extend the
nonnegative Gaussian moments to the line. Their second-to-zeroth ratio
is 13/9. Outside this window the density contributes at most
0.3 exp(−32) to the mass. Hence for r ≥ 20,

    0 ≤ B ≤ τ I,   τ = 0.2 × 0.7979/r × (1 + 0.58 × 13/(9r²)) + 0.3 × 2 × 10⁻¹⁴.

For a fixed integration ray, its mask selects a contiguous interval of
axial orientations of length 2π/3. In the discrete case exactly 2M/3
channels are selected except on a set of integration measure zero.
The mask compressed to P has eigenvalues 2/3 ± a. Summing the geometric
series at harmonic four gives a = √3/(2M sin(2π/M)) and the continuous
value is √3/(4π). The code checks 0.137 < a < 0.139 and 2/3 + a < 0.805
using the sharper upper estimate on a. This proves PBP ≤ 0.805 τ P.

For the cosine alone the mask expectation is 2/3 − a cos(4(δ+e)).
The sign comes from sin(4π/3) < 0. The interval midpoint error satisfies
|e| ≤ π/(2M) < 0.033, or e = 0 for continuous angles. Use

    1 − cos(4u) ≤ 8 sin² u,
    sin²(δ+e) ≤ (|x|/r + 0.033)² ≤ 1.5 x²/r² + 3 × 0.033².

Integrate the constant 2/3 − 0.137 with the previous mass bound. For
the extra term use 1.1 on the Jacobian factor and the same second
moment. On the inner window the resulting coefficient relative to τ
is at most

    2/3 − 0.137 + 8 × 0.139 × (1.5 × 1.1 × 13/(9 × 20²) + 3 × 0.033²) < 0.541.

Add the full 0.3 × 2 × 10⁻¹⁴ allowance for the outer window.

## Mixed terms and dimension

Between orthogonal angular subspaces the cross term of B has norm at
most τ/2, by subtracting (τ/2)I. For the first harmonics still in E⊥
and their higher-harmonic complement, bound C below via the two-by-two
form on the corresponding norms. Use diagonal entries

    0.9999 − μ (1 + p τ + 0.3 × 2 × 10⁻¹⁴),   0.9999 − μ (0.664 + τ)

and off-diagonal −μτ/2. Use p = 0.541 at r = 20 and p = 0.805 at r = 29.
The smaller radii in each range are worst. The script checks positive
diagonals and determinant after subtracting 0.00005 I in each case.

For any shift, the unit triangular lattice has disjoint Voronoi cells
of area √3/2 and circumradius 1/√3. For each disk of radius R in wave
units the count is at most floor(2π(R/1.0036 + 1/√3)²/√3).
One direction per point in the radius-29 disk and a second in the
radius-20 disk give 3,151 + 1,525 = 4,676. The directions and the
Schur complement depend on the shift.

## Replay

```powershell
python tools/bressloff_rank_reduction.py --out replay/rank-reduction.json
python -m unittest discover -s tools -p test_bressloff_rank_reduction.py
```

Numerical tests compare the analytic inequalities to direct angular
matrices, rotated masks and 960-node aperture integrals. These sample
checks are separate from the rational inequalities.
