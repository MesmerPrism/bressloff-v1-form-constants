# Bressloff zero-shift third Schur gap

This diagnostic uses the corrected M96 fields from Figure38-120 and the
repository `FourierOperator` at zero Bloch shift.  It streams the high-space
reconstruction columns to a memmap, so the retained Schur matrix is formed
without holding the full reconstruction in RAM.

The physical perturbation identity is `H = -S J`.  The retained physical
space and the `E = S^{-1} - MU D` space are related by congruence. They are not
the same subspace. Consequently this report does not borrow positivity from
`E`. The ordinary Schur spectrum excludes the first two ordinary modes by
min-max. The generalized pair `(H,S)` supplies the physical-coordinate scale.
it is not the projected inverse-slope spectrum and is not identified with the
full operator without the stated bounds.

## Numerical evidence

The generated report records the full spectra and residuals.  Key values are:

| grid | third ordinary Schur | projected generalized `(H,S)` | three-mode Ritz upper bound | translation-pair residual |
|---|---:|---:|---:|---:|
| N15, M96, 5N field | 0.0028339922 | 0.0030527446 | 0.0030444126 | 1.32e-12 |
| N21, M96, 5N field | 0.0011841296 | 0.0012671301 | 0.0012638215 | 1.86e-12 |

The bound column is the three-mode Rayleigh--Ritz upper bound for the third
full generalized `(H,S)` eigenvalue, using the first three ordinary Schur
eigenvectors and direct full-column actions. The separate conditional lower
bounds in the JSON are `0.0026094983` (N15) and `0.0010902447` (N21), from
high coercivity and the Gram coupling bound. They are not replaced by these
Ritz upper bounds.

The high reconstruction residuals are below `1.0e-11` relative.  The
singular-value/Gram estimates of `||C^-1 B||` are 0.0420753 (N15) and
0.0421156 (N21), with conservative squared coupling factors 1.08592 and
1.08600.  The sampled high coercivity bounds are 0.0744992 and 0.0734068.
For N15, independently applied `eigsh` gives nearby full-H values
`[-1.94e-13, 6.14e-15, 0.00283113, 0.00508653]`, with residuals below
`8.1e-16`.

Both corrected fields were checked with the unshifted stationary correction
operator using the fixed retained bandwidth: 5N/7N maximum residuals are
`9.30e-13/9.31e-13` for N15 and `9.60e-13/9.60e-13` for N21.  The report
contains SHA-256 hashes and the exact generated-data-relative field paths.

The N99 conditional 0.0015 annulus value is only contextual: it uses a
different grid and argument, and is not an independent validation of these
numbers. N21 being below 0.0015 does not falsify that different-grid result
or this calculation. This round is zero shift only; it makes no continuum,
calibration, Floquet, or stability claim (`calibration_claim_allowed=false`,
`stability_claim_allowed=false`).

## Reproduction

From the repository root with NumPy and SciPy available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_gap.py `
  --n15-field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --n21-field Figure38-120/schur_refinement/corrected-n21-5n.npy `
  --work Figure38-121/schur_gap `
  --out reports/bressloff-schur-gap.json `
  --prior-report reports/bressloff-schur-spectrum.json
```

The test file checks the third-eigenvalue selection, Gram singular-value
bound, and congruence lower-bound arithmetic.  The large generated memmaps
are external work products, not report inputs embedded in the files.
