# Figure 38 · Between the measured wave vectors

**Follow-up in 1.10.** The [new interpolation](BRESSLOFF_CLOSURE.md)
and [exact-root analysis](BRESSLOFF_ANNULUS.md) cover the remaining
regions under the updated assumptions. The estimates below describe 1.9.

We tested the same corrected solution as the [directional study](BRESSLOFF_LONGWAVE.md)
with **36 additional finite wave vectors and 16 one-sided boundary
limits**. The first calculation below bounds part of the continuous
space between these measurements. The second controls higher-order
terms in the long-wave calculation independently.

Both estimates are conditional. The finite-wave calculation assumes
a bound on the leading eigenvalue at each vertex. The long-wave
calculation assumes a spectral gap on the complement of the two
translations. We have strong numerical evidence for these inputs.
Residual checks alone cannot prove them.

**All 52 new measurements showed decay.** The largest eigenpair and
nonlinear difference residuals were below 1.984 × 10⁻¹¹. The largest
absolute rate discrepancy was below 9 × 10⁻¹⁵. The smallest measured
decay magnitude among the additional points was 5.113 × 10⁻⁵ at
(1, 0)/16. The area bounds below are rounded down.

| Measurements used | Vertices including conjugates | Area with negative upper estimate |
|---|---:|---:|
| Earlier interior shifts and new edge limits | 144 | 63.59% |
| Add 24 interior measurements | 192 | 85.40% |
| Add the final 12 measurements | 216 | 90.13% |

The [polynomial check](BRESSLOFF_FILTER.md) independently probes the
gap at zero shift. It does not check maximality at the other vertices.
The [transfer calculation](BRESSLOFF_FILTER.md#what-survives-between-cells)
reduces the area bound to 88.02% when allowing for a nearby exact
stationary solution on the same retained band.

## Which field?

This is the even orientation model at 10% above onset with the
finite angular kernel, bias 0.01, 120° reciprocal basis, 48
orientations and 96 aperture nodes. There are 99 retained Fourier
modes per axis. The response is sampled at 297 sites per axis.
See the [source comparison](BRESSLOFF_FIGURE38.md) for what this
solution can tell us about [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

Disturbances can gain a phase of i and j turns along the two cell
coordinates. For −½ < i,j < ½ the retained band is fixed. In units
of the critical wave number the shift vector δ is (i − j/2, √3 j/2).
These coordinates cover one cell in reciprocal space. Write S for
the positive projected multiplication by the sampled response slope.
The linearization μK(δ)S − I is similar to the symmetric matrix

    H(δ) = μ S^(1/2) K(δ) S^(1/2) − I.

Only the diagonal lateral part of K varies. This is the matrix
whose largest eigenvalue we seek to bound.

## How to bound a continuous region

At an exact half step the [previous solver](BRESSLOFF_SECTORS.md)
includes both band edges. The dimension changes there. For interpolation
we recompute the limits from within the square, keeping exactly 99
indices per axis. Simultaneous reversal supplies the opposite point.
We exclude actual half steps from the area claim. The earlier finite
tests at those steps remain valid for their own bands.

For a projected coordinate t the lateral kernel is
f(t) = 0.2 (exp(−t²/2) − exp(−9t²/2)). Its negative second derivative
is 0.2 times

    (1 − u) exp(−u/2) + 9 (9u − 1) exp(−9u/2),   u = t².

The first term decreases on [0,1] and the second peaks at 1/3.
Taking separate maxima on each of 10,000 bins bounds −f″ by 0.918.
Above 1, the first term is nonpositive and the second decreases.
The largest eigenvalue of the weighted average of the aperture
direction outer products is below 0.707. The critical wave number
is below 1.004, μ is below 1 and the response slope is at most
1/(1 − 0.01²). Their product, including the squared wave number,
allows the uniform Hessian lower bound −C with C = 0.67 on every
unit-vector Rayleigh quotient of H.

Adding C |δ|²/2 therefore makes each Rayleigh quotient convex.
The supremum of these convex functions is convex. At every measured
vertex we add 10⁻⁸ to the estimated leading rate and lift by the
same quadratic. **Assuming these heights bound the lifted leading
rates from above**, linear interpolation on any triangle bounds the
lifted rate everywhere inside. We use the lower convex hull of these
heights for a tight triangulation. We then subtract C |δ|²/2.

Inside a subtriangle of diameter L the resulting upper estimate is
at most its largest vertex value plus C L²/6. Indeed, the interpolation
error is C/2 times the sum over unordered pairs of barycentric weight
products times squared pair distances. The weight products sum to
at most 1/3. We subdivide ambiguous triangles into four, up to seven
levels. Only triangles whose whole upper estimate is below −10⁻¹³
count toward the area lower bound. The square-to-Cartesian map has
constant area factor. The [report](../reports/bressloff-gaps.json)
gives area fractions in either coordinate system.

The first pass uses the earlier interior tests, including the freely
chosen directions at 48 orientations, plus the 16 edge limits.
We then add 24 and 12 points in regions with large gaps in the
interpolation estimate. These choices target uncertainty. The area
fraction is neither a fraction of random trials nor a probability.
All additional eigenvectors are checked against the
[nonlinear phase probe](../tools/bressloff_sector_probe.py). A
small residual demonstrates proximity to an eigenpair, without
certifying maximality. The allowance of 10⁻⁸ is a sensitivity
assumption, not a rigorous rounding or solver error bound.

## Independent estimate near zero

For a fixed unit direction and r = |δ| write H(r) = H₀ + r H₁ +
r² H₂ + …, with factorials included in the coefficients.
Use the orthonormalized translation columns T and the even
corrector columns W of the [directional calculation](BRESSLOFF_LONGWAVE.md)
in symmetric coordinates. The [script](../tools/bressloff_gaps.py)
works in the equivalent S metric. T is odd under simultaneous
inversion. W is even and satisfies H₀W + H₁T = E. Even derivatives
preserve parity and odd derivatives exchange it.

For all directions we bound the following operator norms, rounding
up measured quantities. Norms over several Cartesian components
are bounded by their joint Frobenius norm. In particular
(x², xy, y²) has norm at most one for a unit vector (x, y).

| Quantity | Upper budget |
|---|---:|
| ‖H₁‖ | 0.077 |
| ‖W‖ | 1.75 |
| ‖H₂T + H₁W‖ | 0.17 |
| ‖H₀T‖ | 5 × 10⁻¹¹ |
| ‖T*H₀T‖ | 1.4 × 10⁻¹² |
| ‖E‖ | 10⁻¹² |
| Largest eigenvalue of the computed quadratic matrix | −0.00645 |

Uniform bounds for the second through fourth Taylor coefficients
at every point are b = 1.02, c = 1.55, d = 2.1 respectively.
A Gaussian exp(−σ²t²/2) is the characteristic function of σZ for a
standard normal Z. Differentiating under the expectation bounds its
order k derivative by σᵏ E|Z|ᵏ. Sum the two widths 1 and 3 with
factor 0.2, multiply by the critical wave number to power k and the
gain and slope bounds, and divide by k!.

**Assume H₀ ≤ −0.0015 I on T's orthogonal complement.** The third
measured rate was −0.001563718 and the two leading directions were
translations to numerical precision. This motivates the assumption.
At radius r the complement then has negative margin at least

    m = 0.0015 − 0.077r − b r².

Every perturbation can be written as Yv + z for Y = T + rW and
z orthogonal to T, since T*Y = I. Write k = 1.75. By parity the
linear and cubic terms in Y*H(r)Y vanish. Its quadratic term is the
previous projected matrix up to a corrector error bounded by k ‖E‖.
The remaining fourth-order error is bounded by
r⁴(d + 2kc + k²b), expanding the TT, TW and WW terms separately.
The cross coupling to the complement divided by r is bounded by

    L = ‖H₀T‖/r + ‖E‖ + 0.17r + (c + bk) r².

Maximizing the quadratic form over z adds at most r² L²/m per unit
squared coefficient norm. After division by r² the test for negativity is

    ‖T*H₀T‖/r² − 0.00645 + k ‖E‖ + r²(d + 2kc + k²b) + L²/m < 0.

On each of [0.000016, 0.001] and [0.001, 0.009] use the lower endpoint
for inverse powers and the upper endpoint for positive powers and
the margin loss. The two upper values are below −0.00094 and
−0.00111 respectively. Thus the assumptions imply negative growth
at **every direction and every radius in this annulus**, including
the terms beyond quadratic order. This calculation is separate from
the area estimate. We do not add overlapping areas.

## Limits and replay

Neither argument settles the whole plane. Very small nonzero shifts
remain sensitive to the sampled translation offsets. See the
[exact symmetry argument](BRESSLOFF_NEUTRALITY.md) for a different
integration convention. The [spatial test](BRESSLOFF_SPATIAL_RATES.md)
checks changes with cutoff. No estimate here transfers automatically to
an infinite Fourier band, a different gain or finite-amplitude dynamics.

Extract Figure38-bandwidth-fields.zip into `fields/`. The only field
required here is `restart-297.npy`. NumPy and SciPy are required.
The chart also uses Matplotlib.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_gaps.py --states fields --work replay/gaps --out replay/gaps.json
python tools/bressloff_gaps_plot.py --out replay
python -m unittest discover -s tools -p "test_bressloff_gaps.py"
```

The four disjoint groups `edges`, `extra`, `fill` and `graph` may run
separately with `--group` and without `--out`. Then use
`--group assemble --work replay/gaps --out replay/gaps.json`.
The plot and CSV read the archived report. Triangulation and last
digits can vary across numerical libraries.
