# Figure 38 · A growing shape mode at 10% above onset

On the [same fields as the odd-mode test](BRESSLOFF_POSITIVE_ODD_QUADRATURE.md),
we tested changes that preserve inversion through the origin. At all
three gains the leading shape perturbation grew. Its rate decreased
slightly as gain increased, staying positive throughout the samples.

| Gain above onset | Leading rate | Second rate by rank | Leading overlap with previous | Second overlap with previous |
|---|---:|---:|---:|---:|
| 9% | +0.00344458 | −0.00675738 | — | — |
| 9.5% | +0.00341065 | −0.00660376 | 0.99977 | 0.08376 |
| 10% | +0.00337861 | −0.00637917 | 0.99981 | 0.99907 |

The growing perturbation approximately reverses sign under exchange
of the two similar waves. Its overlap exceeds 0.999 at each step.
The small overlap for the second mode between 9% and 9.5% makes
its identity uncertain. We report that rate by rank.

At 10% the ratio 2X/(Y+Z) was 1.86199, compared with 1.86061 in
the [earlier large-X calculation](BRESSLOFF_BEYOND.md) at the same
spatial and angular resolution. The amplitude ratio alone cannot
establish a connection to a different solution family.

## Numerical checks

We used the 63-site grid with 48 orientations and computed the
two leading inversion-even modes at zero shift with 5N response
sampling. The [report](../reports/bressloff-positive-even-high.json)
includes independent analytic and finite-difference Jacobian
checks at 7N. Their residuals were below 10⁻¹⁰. The observed growth
concerns this positive arm. The long-wavelength damping checks in
the [overview](BRESSLOFF_FIGURE38_123.md) concern another field.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_even_high.py --study-root . --project-tools tools --work-dir scratch --status scratch/status.txt --out reports/bressloff-positive-even-high.json --beyond-report reports/bressloff-beyond.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE
```

The unittest suite is `tools/test_bressloff_positive_even_high.py`.
