# Figure 38 local fold normal form

This diagnostic uses the hash-checked N25 M48 `root-n25.npy` field and
locked fold-refinement report. It keeps the finite kernel, 120-degree cell,
bias 0.01, critical gain/wavenumber, N25 spatial grid, M48 angular grid, and
96-node aperture fixed.

With `F(u,e)=(1+e) μ_c K R(u)-u`, the retained Jacobian is evaluated directly.
The inversion-even shape mode has parity residual 0 (using the repository's
one-cell-roll inversion convention) and full residual about 5.63e-13. In the
retained factorization `J=D S-I`, `S` is slope multiplication followed by
projection and `D` is the symmetric finite-kernel convolution. The reported
left candidate is `w=S v/<S v,v>`, with direct adjoint residual about 7.32e-12.

At the approximate root, the transversality coefficient is
`a=<w,F_e>=-3.7937e-2` and the quadratic coefficient is
`b=1/2<w,F_uu[v,v]>=3.3063e-6`. Four centered finite-difference steps from
1e-3 through 1.25e-4 agree within about 2e-10. With the independently measured
`dr/du[v]=0.33870`, the predicted gain curvature is 7.5969e-4, compared with
7.6019e-4 from the locked five-point gain fit (relative difference about
−6.6e-4).

The four leading inversion-even rates are approximately
`7.3e-12, -1.58e-5, -1.27e-3, -7.22e-3`; the nearest gap is 1.58e-5 and all
full eigen residuals are below 2e-13. These are local fixed-grid diagnostics,
not an exact fold proof: the supplied field has a small nonzero shape rate and
the result makes no continuum, global branch, calibration, or stability claim.

Reproduce from the repository root with one CPU thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools;' + $env:PYTHONPATH
python tools/bressloff_fold_normal_form.py --prior-report reports/bressloff-fold-refinement.json --prior-dir Figure38-121/fold_refinement --work-dir Figure38-121/fold_normal_form --status Figure38-121/fold_normal_form/status.txt --out reports/bressloff-fold-normal-form.json --pause-marker Figure38-121/PAUSE
python -m unittest tools.test_bressloff_fold_normal_form
```
