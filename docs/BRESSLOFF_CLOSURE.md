# Figure 38 · Coverage of the full phase square

**Every nonzero phase shift has negative linear growth under the spectral and
numerical assumptions below.** At zero the two translations are neutral.
The [new calculation](../reports/bressloff-closure.json) covers the gaps in
the [earlier interpolation](BRESSLOFF_GAPS.md), including exact half turns.
There is no uniform negative margin as the shift approaches zero.

This result concerns one corrected stationary field at 10% above onset in
our implementation of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
It holds the critical wavelength, bias 0.01, even kernel, 120° cell,
99 × 99 spatial Fourier band, 48 orientations and 96 aperture nodes fixed.
The response is integrated exactly in the target finite equations.
[Continuum refinement](BRESSLOFF_CONTINUUM.md), [branch identification](BRESSLOFF_CONNECTION.md)
and [comparison with the schematic](BRESSLOFF_FIGURE38.md) are separate
tests. Neither nonlinear stability nor stability at infinite resolution follows.

## What was measured and assumed

* We added 27 interior shifts near gaps, then 12 refinements. Joint inversion
  takes the interpolation set from 216 to 294 vertices. Two further solves
  measure limits along the edges. All 41 new rates were negative. At
  (0.126, 0.062) turns the rate was −0.00008285565. Across these solves,
  eigenpair residuals and independent three-phase nonlinear difference
  residuals were below 1.91 × 10⁻¹¹. Rate discrepancies were below 8 × 10⁻¹⁵.
* Assume the largest sampled eigenvalue at **each** outer vertex, edge
  sample and corner is at most the reported rate plus 5 × 10⁻⁶. This
  allows 500 times the previous vertex error. Residuals check the computed
  eigenpair. They cannot rule out a missed faster mode.
* Assume the [one-cell gap](BRESSLOFF_FILTER.md), [stationary field](BRESSLOFF_NEUTRALITY.md)
  and arithmetic estimates used below. Reserve another 10⁻⁶ per vertex
  for transfer to the stationary root. Computations use double precision
  with explicit margins, without interval verification.
* For r ≤ 0.0606 use the [translation analysis](BRESSLOFF_ANNULUS.md).
  Its extended region needs the sampled compression at the three shifted
  vertices and zero bounded above by −0.0015. The [polynomial controls](BRESSLOFF_GUARD.md)
  test the shifted assumptions separately. The smaller radius 0.0167
  requires only the one-cell and field and arithmetic assumptions.

## Transfer to the same stationary root

Let S denote the sampled response slope compressed to a perturbation band.
Isometric Fourier interpolation gives a lower bound from the 297-grid
minimum 0.644802. This also applies when a half turn adds a frequency.
Compare with the slope of the 396-grid solution evaluated at 990 samples
per axis. Through index differences ±99 inclusive, the maximum across
orientations of the sum of absolute coefficient differences is
1.30841 × 10⁻⁸ rounded up. Use 2 × 10⁻⁸. This sum bounds the convolution
operator norm. With the strip estimate from the [earlier transfer](BRESSLOFF_FILTER.md)
the alias contribution is at most

    a = 2 exp(−0.045 (990−99)) / (1 − exp(−0.045 × 990))
    100² (2a + a²) / ((1−0.01²) cos²(1.4)) < 5.35 × 10⁻¹².

For all slopes here use 0.60 I ≤ S ≤ 1.001 I and κ = √(1.001/0.60).
For the symmetric operator H = μ S^(1/2) K S^(1/2) − I, the square-root
difference bound and μ ‖K‖ ≤ 1.2 give a rate change at most
1.2 κ ‖ΔS‖. Before the final root correction this leaves an even-subspace
gap above 0.001499968 and inverse norm below 861.12. The translations
are odd. Repeat the contraction estimate at radius ρ = 10⁻⁹ RMS.
The Lipschitz constant 634 gives contraction below 0.000546 and image
radius at most

    861.12 (10⁻¹² + 1.52 × 10⁻¹⁹ + 634 ρ²/2) < 8.62 × 10⁻¹⁰.

Uniqueness in the earlier 10⁻⁸ even ball identifies the same solution.
The additional slope change is bounded by 99 √48 ρ × 4/(3√3 (1−0.01²)).
The total slope change stays below 5.49 × 10⁻⁷, consistent with the slope
floor. The resulting rate change is below 8.50 × 10⁻⁷.

## Interpolate the kernel, then bound each triangle

Write δ = (i − j/2, √3 j/2) for the phase shift in Cartesian units,
with i and j in [−½, ½] turns, and r = |δ|. First keep the interior
band fixed through its one-sided limits. The lower hull of the vertex
upper bounds plus 0.32 |δ|²/2 chooses the triangles. The number 0.32
only chooses the mesh.

For a point with barycentric weights α, convexity of the largest
eigenvalue bounds the interpolated matrix by the interpolated vertex
rates. Only the diagonal lateral kernel changes. To bound the discrepancy
at each new midpoint, add the largest of

* zero,
* 1.001 times the largest component of K(δ) − Σ αᵢ K(δᵢ) among the
  19 lattice vectors of length ≤ 2 and all 48 orientations, evaluated
  with the same critical wave number and aperture quadrature,
* 0.13 Σ αᵢ |δᵢ − δ|²/2 for all remaining modes.

The last constant follows from bounding negative directional curvature.
Omitted vectors after shifting have length at least √7 − √0.75 > 1.77.
After multiplication by the critical wave number, use radial bins of
width 0.01 from 1.77 through 12 and 512 angular bins on [0, π/2] by
reflection. At bin center radius R, the uncertainty of each projection
is at most 0.005 + Rπ/(4 × 512). For absolute projection in [l,h]
an upper bound on the negative scalar second derivative is

    0.2 (max(1−l²,0) exp(−l²/2) + (81v−9) exp(−4.5v)),
    v = clamp(1/3, l², h²).

Weight the directional outer products by these bounds and aperture
weights. The largest eigenvalue stays below 0.126554. At radii ≥ 12
only one interval of width at most 2 asin(1.38/12) can have projection
below 1.38 in absolute value within the aperture. Multiply the maximum
weight of this interval by the earlier scalar bound 0.918. Outside it
use the decreasing tail 0.2 (81v−9) exp(−4.5v) at v = 1.38². Their sum
is below 0.120702. Including 1.001 × 1.004² gives less than 0.127696,
leaving room inside 0.13.

On each subtriangle of diameter L the [uniform curvature estimate](BRESSLOFF_GAPS.md)
gives an upper bound of the largest nodal bound plus 0.67 L²/6.
Add 10⁻¹² for rounding. Split four ways unless this is negative or all
three vertices lie in the central disk, which is convex. Three levels
sufficed. The 2,210 leaves sum to unit normalized area within 10⁻¹⁰.
Leaves delegated to the disk total 0.0117083125. The largest upper
bound on the remaining leaves is −7.62 × 10⁻⁷ rounded toward zero.

## Half-turn boundaries

The rule |k + i| ≤ 49.5 retains 100 modes at a half turn. Analyze
100 × 99 and 99 × 100 edges separately, with the two new limiting
solves at their ends. Half-turn reindexing and joint inversion supply
the opposite edges and signs. At spacing 1/8 the one-dimensional
interpolation cost is 0.67/512. The worst edge upper bound after all
allowances is below −0.00020965. The exact 100 × 100 corner has sampled
rate −0.00298143, also safely negative under the same budgets.

## Replay

Extract restart-297.npy and restart-396.npy from Figure38-oversampling-fields.zip
into fields, or regenerate them with the [sampling study](BRESSLOFF_OVERSAMPLE.md).
Run from the repository root with single-threaded BLAS.

    python tools/bressloff_closure.py --states fields --work replay/closure --out replay/closure.json
    python tools/bressloff_closure_plot.py --out replay
    python -m unittest discover -s tools -p test_bressloff_closure.py

The shifts and edges groups can run separately with --group and without
--out. Use --group assemble with --work and --out to combine them.
The plot and CSV use the archived report. The tests recompute the
coverage from the archived probe values.
