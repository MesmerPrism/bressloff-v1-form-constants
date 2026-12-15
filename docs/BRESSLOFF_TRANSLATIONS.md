# Figure 38 · Why the two shift rates approach zero

**At 198 samples per axis, the sampling of the nonlinear response
accounts for the small growth of spatial shifts.** At 297 samples
we can still measure a loss of translation symmetry, but the signs
of the two rates are unresolved. At 396 samples the symmetry error
is comparable to floating-point noise. A check at 1,188 samples gives
the same conclusion for the fixed 396-sample field. These tests cannot
establish exact neutrality of a discrete solution.

The [calculation](../tools/bressloff_translations.py) uses the corrected
restart fields from the [response sampling study](BRESSLOFF_OVERSAMPLE.md).
We keep 99 Fourier modes along each spatial axis, 48 orientations, a
single periodic cell with 120° reciprocal basis, the finite angular
kernel, bias 0.01 and gain 10% above onset. These are numerical results
for one implementation of the orientation model in
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

## What breaks the symmetry

Write the two periodic coordinates in radians. A translation
\(T_s u(x)=u(x+s)\) multiplies Fourier mode \(k\) by
\(e^{i k\cdot s}\). Its generator along axis \(j\) is the derivative
\(D_j\), with multiplier \(i k_j\). The kernel \(K\) commutes with
both operations because it acts separately at each Fourier frequency.

Let \(L_p\) interpolate the retained field onto a grid with \(p\)
samples per axis, and \(P_p\) transform samples back to the retained
modes. With bias \(b\), let \(f(z)=\tanh(z)/(1-b\tanh(z))\).
The sampled equation and its Jacobian are

\[
F_p(u)=-u+\mu K P_p f(L_p u),\qquad
J_p v=-v+\mu K P_p[f'(L_p u)L_p v].
\]

Subtracting the derivative of the sampled equation from the Jacobian
applied to the translation direction gives the exact identity

\[
J_p D_j u = D_j F_p(u) + A_{p,j},\qquad
A_{p,j}=\mu K\big(P_p[f'(L_pu)L_pD_j u]-D_jP_pf(L_pu)\big).
\]

The first term measures the spatial derivative of the remaining
equation error. The second measures the loss of translation symmetry.
To see why, let \(g=f(u)\) on the continuous trigonometric
interpolant of the field. Sampling identifies frequencies
\(k+p\ell\) with \(k\). Differentiating before sampling gives each
coefficient its original frequency multiplier. Differentiating after
projection gives it the retained multiplier. Their difference at a
retained mode is

\[
\widehat A_{p,j}(k)=\mu K(k)
\sum_{\ell\in\mathbb Z^2} i p\ell_j\,\widehat g(k+p\ell).
\]

With exact Fourier integrals, only the retained coefficient enters
each projection. A stationary field then has zero rates along its
translation directions. With finite sampling the other terms can
survive even at an exact root. Shifting by a whole number of sampling
steps permutes samples and preserves the equation. General shifts
give the aliased terms different phases.

## Checks on the corrected fields

Each row uses the field corrected at that value of \(p\). Entries are
the larger of the two axis norms, each normalized by
\(\lVert D_j u\rVert_2\) on the retained grid.

| Samples per axis | Jacobian action | Derivative of equation error | Aliasing term | Error of dense alias sum |
|---:|---:|---:|---:|---:|
| 198 | 5.61 × 10⁻⁷ | 6.94 × 10⁻¹⁴ | 5.61 × 10⁻⁷ | 8.78 × 10⁻¹⁴ |
| 297 | 2.83 × 10⁻¹¹ | 5.28 × 10⁻¹⁴ | 2.83 × 10⁻¹¹ | 8.26 × 10⁻¹⁴ |
| 396 | 5.33 × 10⁻¹⁴ | 5.36 × 10⁻¹⁴ | 3.62 × 10⁻¹⁵ | 1.81 × 10⁻¹⁴ |

We compute the two sides of the generator identity separately, using
the native derivative of the full residual and the response difference
inside the kernel. The normalized discrepancy stays below 8 × 10⁻¹⁵
across all cases. As a second check, we sample \(g\) independently
on a 1,188 × 1,188 grid, an integer multiple of every grid in the table.
We group its Fourier coefficients by residue modulo \(p\) and sum the
frequency differences. At the dense Nyquist bin we use the sampled
derivative of cosine interpolation, which is zero. This finite sum still
omits unresolved harmonics. Its discrepancy exceeds the estimated
aliasing term at 396, so the final digits there cannot resolve that term.

### Connection to the archived rates

For comparison with the [stability study](BRESSLOFF_OVERSAMPLE_STABILITY.md)
we use the response slope as a weight. Put \(V=(D_1u,D_2u)\) and
\(W=P_p\,\mathrm{diag}(f'(L_p u))L_p\). Orthonormalizing the two
directions with Gram matrix \(V^T W V\) gives the same projection as
the padded symmetric coordinates, up to basis signs and a common grid
normalization. Only a two-by-two matrix is diagonalized here.

| Samples | Two projected rates, ascending | Largest absolute difference from archived full pair | Larger weighted Jacobian residual |
|---:|---:|---:|---:|
| 198 | +1.61817 × 10⁻⁸, +6.73965 × 10⁻⁸ | 1.48 × 10⁻¹¹ | 8.31 × 10⁻⁷ |
| 297 | signs unresolved | 3.38 × 10⁻¹⁵ | 4.02 × 10⁻¹¹ |
| 396 | signs unresolved | 2.18 × 10⁻¹⁵ | 7.84 × 10⁻¹⁴ |

The rates agree with the archived **projections** within 1.23 × 10⁻¹⁶.
The full eigenvalues can differ because the two-dimensional span need
not be invariant. The table preserves the sign decisions from the full
eigenpair and finite-difference checks. At 396 the weighted residual
differs from the archived value by 1.22 × 10⁻¹⁴. Here the generator is
formed on 99 modes before interpolation, while the archived calculation
differentiated the interpolated samples.

## Continuous shifts of one fixed field

We hold the 396-sample solution fixed and vary only the response grid.
For each shift we compare \(F_p(T_s u)\) with \(T_s F_p(u)\). This
removes the contribution of the original residual, which is appreciable
when the fixed field is evaluated at 198 samples. Entries are absolute
maxima on the retained grid.

| Samples | Original residual | One whole step on each axis in opposite directions | Half step on second axis | Mixed shift |
|---:|---:|---:|---:|---:|
| 198 | 7.43 × 10⁻⁸ | 1.24 × 10⁻¹⁵ | 1.30 × 10⁻⁷ | 6.81 × 10⁻⁸ |
| 297 | 2.09 × 10⁻¹² | 1.38 × 10⁻¹⁵ | 4.91 × 10⁻¹² | 3.43 × 10⁻¹² |
| 396 | 2.78 × 10⁻¹⁴ | 1.30 × 10⁻¹⁵ | 1.26 × 10⁻¹⁵ | 1.40 × 10⁻¹⁵ |
| 1,188 | 2.77 × 10⁻¹⁴ | 1.29 × 10⁻¹⁵ | 1.24 × 10⁻¹⁵ | 1.20 × 10⁻¹⁵ |

One step means \(2\pi/p\). The mixed shift is
\((\pi/\sqrt 2,\pi/\sqrt 3)\) at every resolution. The
[report](../reports/bressloff-translations.json) also gives the shifted
residuals themselves and the quarter- and half-step tests along both
axes. The fixed-field rows measure sensitivity to quadrature, without
claiming a new stationary solution at each grid.

## Reproduce locally

Supply a folder or ZIP containing `restart-198.npy`, `restart-297.npy`
and `restart-396.npy` at its root. The [quadrature solver](../tools/bressloff_oversample.py)
writes these with `--save`. The translation check processes orientations
in chunks, one at a time on the dense grid.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_translations.py --states Figure38-oversampling-fields.zip --out "$env:TEMP/bressloff-translations.json"
Get-FileHash "$env:TEMP/bressloff-translations.json", reports/bressloff-translations.json
python -m unittest discover -s tools -p 'test_bressloff_translations.py'
```

Different numerical libraries may change hashes and near-zero values.
