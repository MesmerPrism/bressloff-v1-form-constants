# Figure 38 · A smaller stationary residual changes the translation test

The [sampling check](BRESSLOFF_TRANSLATION_ORIGIN.md) showed that
the small departure from zero in the translation test tracked the
stationary residual. We tested this explanation with a single
Newton correction at fixed gain on the 33-site grid.

| Quantity | Original field | After correction |
|---|---:|---:|
| Maximum residual at 165 response samples per axis | 9.40 × 10⁻¹³ | 1.22 × 10⁻¹⁵ |
| Maximum residual at 231 response samples per axis | 9.40 × 10⁻¹³ | 1.17 × 10⁻¹⁵ |
| Larger absolute eigenvalue of the projected 2 × 2 block | 2.75 × 10⁻¹³ | 1.49 × 10⁻¹⁶ |
| Spectral norm outside the translation span | 2.78 × 10⁻¹² | 2.95 × 10⁻¹⁵ |

The relative L2 change in the field was only 1.51 × 10⁻¹⁰.
This supports the explanation that the small offset comes from the
accuracy of the stationary solution. Both projected values after
correction are near floating-point precision. We cannot infer their
signs or conclude exact neutrality. The [nonzero-shift bound](BRESSLOFF_TRANSLATION_33.md)
uses the original field and has not been recomputed for the new one.

## Method

The residual is F(u) = μ K f(u) − u. We work with the response slope
S and the symmetric form H = S(I − μ K S). In Fourier coordinates we
solve for a correction δ restricted to the inversion-even subspace
with projector P.

```text
P H P δ = P S F(u)
```

We used 96 orientations, zero shift and fivefold response sampling.
The conjugate gradient calculation used 116 matrix-vector products
and gave a relative linear residual of 9.30 × 10⁻¹¹. We transformed
the correction back into physical coordinates and checked the new
field at both fivefold and sevenfold sampling. Both maximum residuals
fell below 5 × 10⁻¹⁵, so the second allowed correction was unnecessary.

For each field we orthonormalized the two signed Fourier translation
derivatives by QR, calling the resulting basis Q. The table uses
Qᵀ H Q and the spectral norm of (I − Q Qᵀ) H Q. The
[report](../reports/bressloff-translation-polish.json) includes the
individual projected values, symmetry checks and solver diagnostics.
The assumed allowance of 5 × 10⁻¹² remains unchanged.

## Reproduction

The command verifies the original field digest and recomputes the
correction in memory.

```powershell
python tools/bressloff_translation_polish.py `
  --source Figure38-121/gap_scan/corrected-n33-5n.npy `
  --study-root . --out reports/bressloff-translation-polish.json
```
