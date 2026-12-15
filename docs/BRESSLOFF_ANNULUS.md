# Figure 38 · Arbitrarily long waves at the exactly projected root

**Under the assumptions below every nonzero shift of magnitude at
most 0.0606 has negative growth, in every direction.** This includes
arbitrarily small nonzero shifts. At zero itself the two independent
translations have exactly zero rate. With only the one-cell gap and
field and arithmetic assumptions the radius reached here is 0.0167.
Three further spectral assumptions enlarge the region to a hexagon
whose inscribed disk contains the stated radius.

The [previous annulus](BRESSLOFF_GAPS.md) ran from 0.000016 to
0.009. It concerned the sampled operator. Here the object is the
nearby [exactly integrated stationary solution](BRESSLOFF_NEUTRALITY.md)
on the **finite** 99 × 99 Fourier band with 48 orientations. This
distinction is essential. A fixed sampling offset can dominate the
decay rate at extremely long wavelengths. We make use of exact
translation symmetry at the root before dividing any estimates by
the squared wave number.

This calculation concerns the corrected field at 10% above onset
in our implementation of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
It holds the bias at 0.01 and uses the finite angular kernel with
96 aperture nodes. For lattice phase advances (i, j) in turns the
Cartesian wave vector in critical-wave-number units is
(i − j/2, √3 j/2). Its magnitude is r.

## Conditions and results

- Assume the field, quadrature and one-cell estimates in the
  [neutrality analysis](BRESSLOFF_NEUTRALITY.md) and
  [polynomial test](BRESSLOFF_FILTER.md). In particular we need the
  sampled complement bounded above by −0.0015 at zero and the nearby
  inversion-even root within 10⁻⁸ RMS of the 396-sample field. The
  randomized test supplies evidence for the gap.
- Assume the measured norm and error budgets below hold in exact
  arithmetic. The [script](../tools/bressloff_annulus.py) checks
  numerical values in double precision, without interval arithmetic.
- For the extended region also assume the three leading **compressed**
  rates below are underestimated by at most 10⁻⁸. Here compression
  removes the two fixed sampled translations on both input and output.
  These rates alone do not describe the slowly decaying translations.

| Shift | Leading compressed rate | Nonlinear difference residual |
|---|---:|---:|
| (0.07, 0) | −0.001737020 | 1.91 × 10⁻¹¹ |
| (0.07, 0.07) | −0.001632559 | 1.85 × 10⁻¹² |
| (0, 0.07) | −0.001632540 | 1.97 × 10⁻¹² |

Residuals are rounded up. We use independent nonlinear phase
differences with the same fixed projection. The residual checks the
computed eigenpair but cannot exclude a missed leading vector.
Inversion supplies the opposite vertices since it preserves the
translation span. The [report](../reports/bressloff-annulus.json)
gives the following sufficient tests. The last column bounds the
reduced quadratic form divided by r². It determines sign and is
not an estimate of the growth rate itself.

| Region excluding zero | Complement margin, rounded down | Reduced upper bound, rounded up |
|---|---:|---:|
| Disk r ≤ 0.0167, no shifted vertex assumptions | 0.00000479 | −0.00512 |
| Disk r ≤ 0.0606 | 0.000944 | −0.00419 |
| Entire hexagon max(\|i\|, \|j\|, \|i−j\|) ≤ 0.07 | 0.000944 | −0.00271 |

The hexagon's furthest corners are at r = 0.07. That radius is
not covered in every direction. The result addresses linear growth
at a single cutoff and gain. Neither spatial continuum stability
nor nonlinear stability follows.

## Move the field change into a constant matrix

Write S for the projected response slope at the sampled 297-grid
solution, R for its exactly integrated counterpart at the nearby
stationary root and K(r) for the kernel in any fixed unit direction.
Use the sampled symmetric coordinates

    H(r) = μ S^(1/2) K(r) S^(1/2) − I.

The exact-root symmetric matrix μ R^(1/2) K(r) R^(1/2) − I has the
same inertia as its congruence by S^(1/2) R^(−1/2), namely

    A(r) = H(r) + Δ,    Δ = I − S^(1/2) R^(−1) S^(1/2).

The change Δ is independent of r. The [operator transfer](BRESSLOFF_FILTER.md)
bounds the slope difference by the sum of 2 × 10⁻⁸, the analytic
alias tail at 990 samples and 99 √48 × 10⁻⁸ sup |f″|. Denote the
result, below 5.301 × 10⁻⁶, by s. We use S ≥ 0.64 I from the measured
minimum sampled slope 0.644802. Therefore

    ‖Δ‖ ≤ s/(0.64 − s) ≤ δ = 8.5 × 10⁻⁶.

Let D and D′ contain the two spatial derivatives of the sampled
and exact fields in radian lattice coordinates. Norms use RMS
normalization. A common invertible change B of the two columns
makes T = S^(1/2) D B orthonormal. The exact null vectors of A(0)
are the columns of

    X = S^(−1/2) R D′ B = T + U.

Indeed the exact field Jacobian annihilates D′. The 297 and 396
fields differ by 9.814 × 10⁻¹³ RMS, rounded up. Allow 2 × 10⁻¹².
The derivative difference has norm at most √2 × 49 times the RMS
field difference on this band. The 396-field derivative singular
value bound 0.25 therefore gives at least 0.249 at the sampled
field. Thus ‖B‖ ≤ 1/(√0.64 × 0.249). Splitting the change into the
slope and derivative contributions gives

    ‖U‖ ≤ s/0.64 + 1.001 √2 × 49 (10⁻⁸ + 2 × 10⁻¹²)/(0.64 × 0.249)
        ≤ u = 1.3 × 10⁻⁵.

## Control the complement

Put Q = I − TT*. On the range of Q the sampled H(0) is assumed
bounded above by −0.0015 I. Write Hₙ for Taylor coefficients at
zero, with factorials included. The [earlier calculation](BRESSLOFF_GAPS.md)
gives ‖H₁‖ ≤ a = 0.077. Uniform bounds b, c, d, e, f on orders two
through six, at every point, are 0.72, 1.08, 1.48, 1.88 and 2.21.
For order n use

    0.2 (1 + 3ⁿ) E|Z|ⁿ 1.004ⁿ × 1.001 × 0.707 / n!

with Z standard normal. This differentiates the Gaussian characteristic
functions as in the earlier bound. For n ≥ 2 the aperture average
of the absolute directional cosine to power n is bounded by the
second moment, at most 0.707.

The resulting negative margin of QA(r)Q on the complement is at
least 0.0015 − ar − br² − δ. An alternative inside the hexagon
uses the [convex interpolation inequality](BRESSLOFF_GAPS.md)
with the same constant 0.67, since restricting the Rayleigh
quotients to a fixed subspace preserves that inequality. Join
the six corners to zero. Every triangle has diameter 0.07, with
sampled compressed rates at its three vertices bounded by −0.0015.
The margin is therefore at least 0.0015 − 0.67 × 0.07²/6 − δ.
Call the available positive margin m.

## Follow the translations to second order

For each direction form two column pairs W, V in the range of Q.
The first solves an even equation, and the second an odd equation
on the complement. Their residuals satisfy

    H₀ W + H₁ T = E₁,
    Q (H₀ V + H₁ W + H₂ T) = E₂.

Parity makes the first equation automatically orthogonal to T. Four
first and six second correctors cover the Cartesian monomials of
degrees one and two. The largest measured residual was below 8.14 ×
10⁻¹³. Allow η = 10⁻⁹ for either residual pair uniformly over directions.

Take Y = X + rW + r²V. Every perturbation can be written Yv + z with
Qz = z, since T*Y = I + T*U is invertible. Define

    P₃ = H₃ T + H₂ W + H₁ V,
    P₄ = H₄ T + H₃ W + H₂ V.

The program bounds ‖W‖, ‖V‖, ‖P₃‖, ‖P₄‖ by k, j, p, q and
‖T*P₄ + W*P₃‖ by h. Each is a homogeneous polynomial in the
two components of a unit vector. The vector of monomials without
binomial weights has norm at most one. Stacking the coefficient
matrices and taking the spectral norm thus gives a uniform bound,
using horizontal stacking for vector-valued operators and vertical
stacking for the final 2 × 2 matrix polynomial. For vectors represented
before slope weighting we include a factor √1.001. We allow 10⁻⁶
above the measured norms. The order-three and order-four symbols are
tested against centered differences. Recomputing T*(H₂T + H₁W)
also checks the earlier [quadratic matrix](BRESSLOFF_LONGWAVE.md).

Because A(0)X = 0, the constant term vanishes exactly. Joint inversion
makes Y*A(r)Y even in r. At order two the sampled coefficient is the
earlier quadratic matrix plus W*E₁. At order four it is T*P₄ + W*P₃
plus V*E₂. Here the terms with X against A(0) vanish before comparing
with T. Bounding the changes due to U and Δ gives

    B₂ = −0.00645 + kη + u[(2+u)b + 2ak] + δk²,
    B₄ = h + jη + u[(2+u)d + 2ck + 2bj] + δj²,
    B₆ = f(1+u)² + 2e(1+u)k + d[k² + 2(1+u)j] + 2ckj + bj².

Taylor remainders for the six products of X, W and V bound the
form by r²(B₂ + r²B₄ + r⁴B₆) times ‖v‖². The cross term satisfies
‖QA(r)Y‖ ≤ rL with

    L = η + ua + δk + r(η + ub + δj) + r²(p + uc)
        + r³(q + ud) + r⁴[(1+u)e + dk + cj].

Maximizing over z contributes at most r² L²/m times ‖v‖². Hence
strict negativity follows when

    B₂ + r² B₄ + r⁴ B₆ + L²/m < 0.

All positive costs are nondecreasing in r. Testing the largest
radius suffices all the way down to arbitrarily small positive r.
This estimate does not require extrapolating a measured growth
rate through numerical noise at zero.

## Reproduce

Extract Figure38-oversampling-fields.zip into `fields/`. Use the
297 and 396 restart arrays and the archived reports with NumPy and
SciPy. The script saves intermediate corrector vectors locally.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_annulus.py --states fields --work replay/annulus --out replay/annulus.json
python -m unittest discover -s tools -p "test_bressloff_annulus.py"
```

For parallel jobs run `--group vertices` and `--group correctors`
without `--out` into the same directory. Then run `--group norms`
with `--out`. To assemble from completed checkpoints use
`--group assemble --work replay/annulus --out replay/annulus.json`.
