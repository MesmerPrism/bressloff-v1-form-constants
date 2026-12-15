# Figure 38 · An independent check for a missed slow mode

Two arguments depend on a spectral gap. The [long-wave estimate](BRESSLOFF_GAPS.md)
uses a gap on the complement of the two translations. The
[existence argument](BRESSLOFF_NEUTRALITY.md) needs invertibility
on the inversion-even subspace. This test probes both using a
single polynomial recurrence. It is independent of the earlier
Arnoldi starting vector and iteration. It shares the field and kernel.

**The test did not detect a missed slow mode.** The input vector
had Euclidean norm 685.53. The output norm was 502.73, or 456.47
in the slope metric, well below the 10,000 cutoff. For a fixed
operator with an additional rate at or above −0.0015 the chance
of passing this test is below 2.84 × 10⁻¹² in the ideal calculation
and below 3.03 × 10⁻⁵ with the assumed per-step error budget.
These bounds concern random starts, conditional on the assumptions
below. The [report](../reports/bressloff-filter.json) includes the
input budgets, observed norms and transferred bounds.

## The operator under test

Use the 99-mode, 48-orientation restart with 297 response samples
per side, at 10% above onset in the finite-kernel orientation model.
The underlying equations are from [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
Write S for the sampled slope on the retained Fourier band, K for
the symmetric kernel and J = μKS − I. Work in centered Fourier
coordinates. The field is real and inversion-even, so the slope
convolution is real. Testing the real coefficient matrix suffices
for its complex extension.

Let Q be the S-orthogonal projection off the two translation
vectors. We test the compression of QJQ to the range of Q.
It is self-adjoint in the S metric. On that range, map the interval
[−1.02, −0.00156] linearly to [−1, 1]. The lower endpoint allows
for local kernel eigenvalues down to −0.01, a nonnegative lateral
multiplier, μ < 1 and a slope bounded by 1.001. The upper endpoint
is just above the previously measured third rate of −0.0015637181.
The proposed gap is 0.0015.

## Why an outlier is detectable

Apply the Chebyshev polynomial of degree 2,460 to the rescaled
operator, starting with Q applied to one vector of independent
standard normal variates. The [script](../tools/bressloff_filter.py)
records the fixed seed. Inside the interval the polynomial stays
between −1 and 1. At a rate at least −0.0015 its argument x is at
least 1 + δ, where δ = 2(0.00156 − 0.0015)/(1.02 − 0.00156).
Its amplification is at least

    A = cosh(2460 arcosh(1 + δ)) > 1.25 × 10¹⁶.

If there is such an eigenvalue, choose one associated S-unit vector
v independently of the random start a. Its coefficient v* S a has
variance v* S² v ≥ 0.05, assuming S ≥ 0.05 I. Projection leaves
this coefficient unchanged. For the final weighted norm to be below
10,000 in exact arithmetic this coefficient must lie in an interval
of radius 10,000/A about zero. The normal density bound gives a
miss probability at most √(2/(0.05π)) times that radius.

For a second, more conservative calculation assume an initial
projection defect and every subsequent recurrence defect have
S norm at most ε = 10⁻⁹ relative to the ideal recurrence evaluated
on the computed preceding vectors. This is an **absolute** norm
budget per step. The initial defect contributes ε in input units.
Subsequent defects contribute at most ε/δ in the same units. To
see this, for an argument x > 1 an additive defect at step j ≥ 1
propagates through the Chebyshev polynomial U of the second kind.
For m = 2,460,

    Σ U_k(x) = [T_m(x) − 1 + (x − 1) U_(m−1)(x)] / [2(x − 1)]
    (x − 1) U_(m−1)(x) / T_m(x) ≤ √((x − 1)/(x + 1)),

where the sum runs from k = 0 to m − 1. Thus the sum divided by
T_m(x) is at most 1/(x − 1). The conservative miss bound uses the
radius 10,000/A + ε(1 + 1/δ).

This is a false-negative bound for a fixed operator under the
Gaussian sampling model and the stated numerical assumptions.
It is not a posterior probability for the spectrum. The seed fixes
one pseudorandom realization for replay. Floating-point step errors
are not interval-certified. A large norm would require investigation
and would not by itself prove a growing mode.

## Transferring the check to exact spatial integration

The two [stationary fields](BRESSLOFF_OVERSAMPLE.md) were corrected
at 297 and 396 samples respectively. We compare the slope of the first
at 297 against that of the second at 990 samples. Only differences of
retained indices, −98 through 98, enter convolution. The largest
sum of absolute coefficient differences over those indices for any
orientation is 1.181 × 10⁻⁸ rounded up. We allow 2 × 10⁻⁸.
This comparison includes both the change of field and the change
of quadrature.

For the second field use the strip bounds in the
[neutrality argument](BRESSLOFF_NEUTRALITY.md). With imaginary
part at most 1.4 in a strip of width 0.045, the shifted tanh
derivative has modulus bounded by M = 1/[(1 − 0.01²) cos²(1.4)].
At each retained difference index, the absolute alias tail is at most
M(2a + a²), with a = 2 exp(−0.045(990 − 98))/(1 − exp(−0.045 × 990)).
Each row of one slope block contains at most 99² entries. This
gives the additional operator error in the [report](../reports/bressloff-filter.json).

To transfer ordered eigenvalues, compare the symmetric matrices
μ S^(1/2) K S^(1/2) − I. For two positive matrices S and R bounded
below by 0.05 I, the norm of the difference of the square roots
is at most ‖S − R‖/(2√0.05). This follows by solving the Sylvester
equation for the difference with the integral of the two decaying
matrix exponentials. With the common upper slope bound 1.001 and
‖μK‖ ≤ 1.2, eigenvalues change by at most
1.2 √(1.001/0.05) ‖S − R‖.

The even subspace lies in the complement because the translations
are odd. Hence the tested gap, if valid, transfers to the exactly
integrated even problem with more than 0.001 remaining. This
suffices for the contraction argument. On the full space the
min–max principle also bounds the third largest eigenvalue by
the top of the compression. At the nearby root the additional slope
change is at most 99 √48 × 10⁻⁸ sup|f″|. The lower slope bound still
holds because the maximum field amplitude is at most 2.1 plus
99 √48 × 10⁻⁸. Applying the same perturbation estimate again leaves
a gap above 0.00147 for the third eigenvalue. The other two rates
are exactly zero by translation symmetry at the root.

**These conclusions are conditional on the gap test, numerical
budgets and field bounds.** They apply to one cell with exactly
integrated spatial response at the finite 99-mode cutoff.
The gap test itself does not test the other wave vectors, the continuum
limit or the long-time dynamics of large disturbances.

## What survives between cells?

For an interior Bloch shift the slope operator is unchanged by the
carrier. The same norm bounds apply because the local kernel has
norm one and the lateral multiplier lies between 0 and 0.2.
Consequently, under the preceding assumptions, the ordered rates
at the nearby exact root differ from those of the 297-sample field
by at most 3 × 10⁻⁵, uniformly in the shift. We increased every
vertex allowance in the [finite-wave estimate](BRESSLOFF_GAPS.md)
by that amount. This retains a negative upper bound on **at least
88.02% of the reciprocal cell**. It still assumes that the initial
vertex estimates do not underestimate the leading rates by more than
10⁻⁸. The additional margin covers the change of slope operator
and field only. This transfer does not cover the whole cell or
preserve the separate small-radius estimate automatically.

## Reproduce

Extract Figure38-oversampling-fields.zip to `fields/` for the
two restart arrays. Install NumPy and SciPy. The calculation uses
one thread and does not form the full matrix.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_filter.py --states fields --work replay/filter --out replay/filter.json
python -m unittest discover -s tools -p "test_bressloff_filter.py"
```

With saved checkpoints, omit `--states fields` and use `--assemble`.
Compare norms and bounds across platforms. The last digits may vary.
