# Figure 38 · How the alignment changes the midpoint test

At 1.032% above onset, the [earlier midpoint test](BRESSLOFF_BRANCH_ZERO.md)
stopped after 12 Newton steps. The residual was still 1.72 × 10⁻⁸.
We recovered that result with the original input fields on the
45-site grid with 72 orientations.

We then aligned the two patterns
before averaging them. The best retained alignment used a translation
alone. The translation optimizer reached its iteration limit. We
checked the distance independently in Fourier space and obtained
0.428166500472 relative to the positive pattern, inside the earlier
interval.

We formed three starting fields by varying the share of the switched
pattern in the mixture. The two endpoints were the unequal positive
pattern with X > Y and the switched pattern from the roll side.

| Switched share | Solution after correction | Relative distance to that solution after translation |
|---|---|---:|
| 25% | Positive | 3.81 × 10⁻¹⁴ |
| 50% | Positive | 2.09 × 10⁻¹³ |
| 75% | Switched | 1.13 × 10⁻¹³ |

All three corrections returned to known solutions. Each distance
uses the norm of the matching endpoint. Moving the patterns relative
to each other changed the outcome of the midpoint test. These
iterations describe how the solver responds to its starting field.
They do not trace a path of stationary solutions between the endpoints.


## Checking the translation

The calculation starts from the [two archived fields](BRESSLOFF_BRANCH_ANGULAR.md).
It considers all 12 lattice symmetries and excludes transformations that
would discard Fourier coefficients above the numerical tolerance. The
identity with a translation gives the smallest measured distance among
the retained actions.

We checked the translation separately by differentiating the squared
relative distance in Fourier space. Two Newton steps on the translation
coordinates changed the shift by about 1.45 × 10⁻⁹ radians in Euclidean
norm. Both eigenvalues of the Hessian were positive, about 0.409 and
1.620. The corrected distance remained inside the
[earlier bounds](BRESSLOFF_BRANCH_ZERO.md). This supports a local
minimum. We left the original seeds unchanged for the field solves.

Every accepted field had a maximum stationary residual below 10⁻¹⁵
on both the 5N and 7N response grids. The two translation gauges
had residuals below 10⁻¹⁴. The distances in the table come from direct
subtraction after translation. Subtracting nearly equal energies to
recover a small distance can lose precision.

## Reproduction

Run from the repository root with the archived 1.19 fields extracted.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_aligned_midpoint.py --repo-root . --input-dir Figure38-119/branch_angular --validated-report reports/bressloff-branch-angular.json --out reports/bressloff-aligned-midpoint.json --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```
