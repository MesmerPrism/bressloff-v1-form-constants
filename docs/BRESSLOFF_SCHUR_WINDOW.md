# Figure 38 · Two-mode weak-shift Schur window

This separate study improves the local finite N15/M96 weak-shift control using
the two slow ordinary eigenmodes of the complete physical Hessian. It imports
the locked 1.21 patch and confirmed 1.20 spectrum read-only. It does not edit
or replace either study.

## Certificate

At the confirmed weak shift, `eigsh(which='SA', k=4, v0=deterministic,
ncv=48)` supplies four ordinary eigenvalues and an orthonormal two-column basis
`U` from the first two. The reported basis residual is
`||H0 U-U(U.T H0 U)||`, checked directly.

The implementation rejects the certificate unless the required Weyl ordering
`max eig(U.T H0 U) < g-residual` holds before transferring the complement
bound. It also checks `||U.T U-I||`, the confirmed field and full-report hashes,
and exactly 450 finite nondecreasing Schur eigenvalues.

The confirmed third Schur eigenvalue is reduced by its reported error and the
floating-point margin. Combining it with the high-block coercivity and the
explicit `QHP` coupling ratio from `schur_patch` gives

`g = min(S3_lower, C_lower)/(1+||QHP||/C_lower)^2`.

The min–max principle gives `H0 >= g` on the complement of the two-mode
space. In the `U ⊕ U-perp` basis, deleting the off-diagonal block costs at most
the measured eigenspace residual. For a shift of Euclidean native-coordinate
length `r`, the complement is therefore bounded below by
`g - residual - Delta_global(r)`, where `Delta_global` uses the patch’s
analytic diagonal Lipschitz bound, the native curvature envelope, and the
two-endpoint `0.4 exp(-50)` trim allowance.

For the slow block, analytic derivative matrices `dH/ds_x` and `dH/ds_y` are
formed from the exact `roots_legendre` WIDER quadrature. Their `U`-projected
Frobenius norms bound the linear 2-by-2 change; their `U-perp` actions bound
the cross block. The quadratic curvature/trim remainder is added separately.
The Schur complement of the perturbed high block is then bounded by subtracting
`cross_bound^2/complement_lower` from the 2-by-2 projected block. The baseline
eigenspace residual is included in `cross_bound` even at zero shift. Positivity is
accepted only when its first principal minor and determinant are positive. The
largest accepted radius is multiplied by an explicit `0.90` slack.

## Result and replay

The generated report records the full eigsh basis, residuals, derivative norms,
`g`, determinant certificate, and direct eigsh replays at zero, half-radius,
and four signed axis boundary shifts. These are finite sampled diagnostics:
they do not imply global stability, stationarity, or continuum positivity.

Run from the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_schur_window.py `
  --field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --spectrum reports/bressloff-schur-spectrum.json `
  --out reports/bressloff-schur-window.json
python -m unittest test_bressloff_schur_window.py
```

The field hash, N15/M96 dimensions, weak shift, slope range, high coercivity,
full report hash, and complete ordered 450-eigenvalue input are guarded.
Estimates are conditional floating-point calculations, not a computer-assisted
proof. Calibration and stability claim flags are false.
