# Figure 38 · positive unequal fold refinement

This diagnostic refines the documented inversion-even positive unequal fold
near `X/Y=0.679739`. It hydrates fresh N19 continuation anchors with
`bressloff_connection.near` in a temporary directory, applies controlled-ratio
`bressloff_connection.through` corrections at five nearby ratios, and repeats
the corrected states independently at N25. The finite angular model is
explicitly M48 with 96 aperture nodes, bias 0.01, and the same finite kernel at
both resolutions.

The inversion-even amplitude-difference eigenvalue is checked for residual and
continuity. A ten-step N19 bisection refines the sign-changing ratio bracket to
below `2e-6`; the N25 root is independently corrected from the N19 bracket.
Corrected gains are fitted locally against ratio to compare the spectral fold
with the sampled gain minimum. Every representative state is archived with a
SHA-256 hash and shape, and 3N/5N stationary and independent defects are
reported.

At the N25 refined root, an independent periodic inversion-odd spectral check
also removes translation-overlapping modes and records the leading odd-sector
rates and 3N/5N defects. This is a root-only sign diagnostic and does not reuse
or extend the earlier X>Y odd-onset arm.

Run from the repository root with the repository `tools` directory on `PYTHONPATH`:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools;' + $env:PYTHONPATH
python tools/bressloff_fold_refinement.py --work-dir Figure38-121/fold_refinement --status Figure38-121/fold_refinement/status.txt --out reports/bressloff-fold-refinement.json --pause-marker Figure38-121/PAUSE
python -m unittest tools.test_bressloff_fold_refinement
```

This is finite-grid sampled evidence for the positive unequal inversion-even
branch. It is distinct from the equal hexagon and switched branch and makes no
calibration, global stability, continuum, or Figure 38 identification claim.
