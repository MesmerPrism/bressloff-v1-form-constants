# Figure 38 angular fold refinement

This diagnostic consumes only the locked N25 M48 fields and report from
`Figure38-121/fold_refinement`. It resamples the periodic angular coordinate to
M72, while retaining N25, the finite kernel, 120-degree cell, bias 0.01, and
96-node aperture. The M48 and M72 critical parameters are recorded separately;
the angular change is not treated as a change of gain convention.

The positive X<Y inversion-even arm also uses the locked narrow M48 bracket
endpoints 0.6797382812500044 and 0.6797397460937543. Their shape rates have
opposite signs, and the measured unprojected eigen residual is below the
absolute rate at each endpoint at both M48 and M72. Centered gain fits give
vertices 0.6797388111 (M48) and 0.6797388089 (M72). The M72 shape-zero
refinement retains a bracket no wider than 1.47e-6; it is an estimate, not an
exact junction. The sampled product is positive, translation-free shape modes
track continuously, and 3N/5N stationary and independent defects remain below
3e-15 at the refined root.

Full retained-space, unprojected eigen residuals are 5.6e-13 at M48 and
1.36e-12 at M72 for the sampled states. The M72 residual is small relative to
the endpoint sign margins but is not evidence for more digits than the stated
bracket. The M72 critical wavenumber is recomputed and differs from M48 by
about 5.72e-8, a possible angular-resolution confound. A fixed-old-M48-q and
critical-normalization M72 control is included separately and does not replace
the main evidence. This is a finite-grid sampled diagnostic only: it makes no continuum,
global branch, calibration, or stability claim and does not replace the
earlier M48 fold-refinement study.

Reproduce from the repository root with one CPU thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools;' + $env:PYTHONPATH
python tools/bressloff_fold_angular.py --prior-report reports/bressloff-fold-refinement.json --prior-dir Figure38-121/fold_refinement --work-dir Figure38-121/fold_angular --status Figure38-121/fold_angular/status.txt --out reports/bressloff-fold-angular.json --pause-marker Figure38-121/PAUSE
python -m unittest tools.test_bressloff_fold_angular
```
