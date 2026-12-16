# Figure 38 · Complete reduced sign test at two shifts

We evaluated the whole reduced matrix at **N15 M96**. In the
[report](../reports/bressloff-schur-spectrum.json) N is the number of
spatial frequencies per axis and M is the number of orientations.
The 21,600-dimensional field has 450 retained and 21,150 complementary
directions. The following counts are numerical results for the
discretized operator at the stated parameters.

| Bloch shift | Positive | Unresolved | Negative | Smallest three Schur eigenvalues |
|---|---:|---:|---:|---|
| (0, 0) | 448 | 2 | 0 | −1.95e−13, 4.76e−15, 2.8340e−3 |
| (0.0090037551544, 0.0040176760801) | 450 | 0 | 0 | 4.12189e−7, 2.33810e−6, 2.8361e−3 |

The two unresolved directions have squared projections above 0.999999
onto the plane spanned by the retained spatial derivatives of the
equilibrium. At the second shift those projections are 0.99990 and
0.99996. Both zero-shift values are consistent with translation
neutrality. The weak-shift minimum is positive by more than the
estimated error from the linear solves. Schur eigenvalues test signs
of a quadratic form. Their magnitudes are not growth rates.

## From a field to a matrix

We started from the [3N calculation](BRESSLOFF_SCHUR_ACTION.md) and
corrected the field on 5N. The maximum stationary defects were
9.31e−13 on 5N and 7N, and 2.06e−9 when evaluated on 3N. All three
evaluations retained the same 15 spatial frequencies per axis.
We used the unshifted field in both perturbation calculations.

Let S be multiplication by the sampled response slope compressed to
the retained Fourier band, and D the shifted connectivity. We compute

    H = S − μ S D S = −S J.

Here J is the linearized growth operator. S is positive definite, so
positive H implies negative growth for that finite system. We use the
full complex Bloch sector. Inversion symmetry makes the convolution
coefficients real to numerical precision in Fourier coordinates.
The blocks for opposite frequencies need not agree. An independent
complex physical-space probe matched the cached action to relative
error below 6e−16 at each shift. See also the
[explicit Fourier controls](BRESSLOFF_SCHUR_REFERENCE.md).

## Why the eliminated block is positive

P projects onto cos(2θ) and sin(2θ) at every spatial frequency. Take
a complementary vector h with Ph = 0 and put y = S h. If a and b are
the smallest and largest sampled slopes, then a I ≤ S ≤ b I.
Since P annihilates h,

    ‖P y‖ ≤ ‖S − (a+b)I/2‖ ‖h‖ ≤ (b−a) ‖y‖ / (2a).

Denote the last coefficient, capped at one, by r. For the local angular
matrix L we evaluate c = λmax(L − 0.33 P) on one angular block. If d
is the largest lateral multiplier, the connectivity form on y is
at most (c + 0.33 r² + d) ‖y‖². Also ⟨h,S h⟩ ≥ ‖y‖²/b. When the
quantity in parentheses below is positive we obtain

    ⟨h,H h⟩ ≥ a² (1/b − μ(c + 0.33 r² + d)) ‖h‖².

The resulting lower bound γ exceeds 0.074 at both shifts. This argument
applies to the physical-variable split used here. It does not import
the different [rank reduction](BRESSLOFF_RANK_REDUCTION.md) bound.

## How the sign test accounts for coupling

In the orthogonal split write H in blocks A, B*, B, C. The reduced
form is A − B* C⁻¹ B. Since C ≥ γ I, completing the square leaves
the reduced form as the only possible source of nonpositive
directions. We solved once per retained basis vector, measured every
complementary residual and assembled all 450 columns. For residual
matrix R, the operator error of the assembled matrix is bounded by

    ‖B‖ ‖C⁻¹‖ ‖R‖ ≤ ‖H‖ ‖R‖F / γ.

The conjugate-gradient iteration uses vectors in the full coordinate
array. Its projected operator has a null block on the retained space.
The right-hand side and initial iterate are complementary in exact
arithmetic. We project the computed correction again before forming
each column, then measure the actual complementary residual on that
reconstruction. The estimate uses those residuals regardless of the
iteration's internal stopping criterion.

We bounded ‖H‖ by b + μ b² ‖D‖, using the sum of the local norm
and maximum absolute lateral multiplier for ‖D‖. We symmetrized the
result, diagonalized it and added the Frobenius norm of the
eigendecomposition residual. The resulting numerical allowances
were below 3.21e−11 at each shift.

These estimates assume exact arithmetic for the displayed inequalities.
The implementation uses ordinary floating point. They omit directed
rounding bounds, errors in the stationary solution, omitted frequencies,
angular truncation, and unsampled shifts. Two finite sign tests leave
continuum stability open.

## Replay

From the repository root with the archived 1.20 data extracted, run
with one BLAS thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_schur_spectrum.py `
  --corrected-source Figure38-120/schur_action/corrected-n15.npy `
  --work replay/schur_spectrum --out replay/schur-spectrum.json
python -m unittest discover -s tools -p test_bressloff_schur_spectrum.py
```
