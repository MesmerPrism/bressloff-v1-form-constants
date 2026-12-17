# Figure 38 · Why do the translation modes look slightly nonzero?

On the [33-site grid](BRESSLOFF_TRANSLATION_33.md) the two slowest
directions at zero shift are close to translations of the pattern.
We examined the effect of translating the same corrected field at
four different resolutions of the nonlinear response. The spatial
cutoff and all 96 orientations stayed fixed.

| Response samples per axis | Smaller projected value | Larger projected value | Sampling contribution, spectral norm |
|---:|---:|---:|---:|
| 99 | −1.388 × 10⁻¹⁰ | 1.590 × 10⁻¹¹ | 1.571 × 10⁻¹⁰ |
| 165 | −1.085 × 10⁻¹³ | 2.754 × 10⁻¹³ | < 5 × 10⁻¹⁶ |
| 231 | −1.084 × 10⁻¹³ | 2.755 × 10⁻¹³ | < 5 × 10⁻¹⁶ |
| 297 | −1.084 × 10⁻¹³ | 2.756 × 10⁻¹³ | < 5 × 10⁻¹⁶ |

At 99 samples the nonlinear sampling error dominates. At 165 and
above, the derivative of the small residual left by the stationary
solve accounts for the projected values to within rounding error.
Those values lie inside the assumed 5 × 10⁻¹² allowance. The table
describes a two-dimensional restriction of the damping form. It
cannot determine the signs of the full eigenvalues at zero shift.

## Separating the two contributions

Write F(u) = μ K f(u) − u for the stationary residual, J for its
derivative and S for the projected response slope. A translation
derivative D commutes with the linear kernel K. This gives

```text
−J Du = −D F(u) + μ K [D f(u) − S Du].
```

The square bracket measures how much the sampled response departs
from the chain rule for a translation. We use signed Fourier
frequencies, omitting the common imaginary unit from both derivative
columns. The columns G have a QR decomposition G = Q R. We multiply
each pair of terms on the right by the inverse of R and apply S before
projecting onto Q. The two matrices then add to the restriction of
H = −S J in an ordinary orthonormal basis.

At 165 samples, the two resampled actions agree with the
[Fourier implementation](BRESSLOFF_SCHUR_33.md) to within
7 × 10⁻¹⁶ in Euclidean norm. The component of H Q outside the
translation span has spectral norm 2.78 × 10⁻¹². The
[report](../reports/bressloff-translation-origin.json) gives both
matrices, action norms and residuals for all four sampling grids.

## Reproduction

Run from the study root with the generated 1.21 field available.

```powershell
python tools/bressloff_translation_origin.py `
  --source Figure38-121/gap_scan/corrected-n33-5n.npy `
  --work Figure38-125/translation_origin --repo-tools tools `
  --out reports/bressloff-translation-origin.json
```
