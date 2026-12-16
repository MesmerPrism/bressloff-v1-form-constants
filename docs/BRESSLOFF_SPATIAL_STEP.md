# Figure 38 · Testing a spatial forecast at N423

The [new calculation](../reports/bressloff-spatial-step.json) compares two
successive refinements of the stationary field and its two tracked
perturbations. All inputs have 96 orientations, the same gain and the same
nonzero Bloch shift. N counts retained spatial frequencies along each axis.

## Rates

| N | Mode | Finer rate | Relative change | With integration error |
|---|---|---:|---:|---:|
| 351 → 387 | first | -3.86901082e-7 | 0.06699% | 0.06423% to 0.06975% |
| 351 → 387 | neighbor | -2.12284118e-6 | 0.08743% | 0.08714% to 0.08773% |
| 387 → 423 | first | -3.86693058e-7 | 0.05380% | 0.05115% to 0.05644% |
| 387 → 423 | neighbor | -2.12133909e-6 | 0.07081% | 0.07056% to 0.07106% |

For a coarse rate a and a finer rate b the point estimate is
|a − b| / |b|. With estimated error radii r and s the lower endpoint
is max(0, |a − b| − r − s) / (|b| + s). The upper endpoint is
(|a − b| + r + s) / (|b| − s). The [earlier integration procedure](BRESSLOFF_CROSS_BUDGET.md)
adds estimated response and aperture errors to the residual allowance.
The report stores unrounded endpoints and a separate comparison using
only solver residuals. The criterion for a small step is an upper
endpoint below 0.1%.

## Changes in shape

| N | Mode | Absolute cosine | Retained change | New shell norm | Shell share of squared change |
|---|---|---:|---:|---:|---:|
| 351 → 387 | first | 0.99988221 | 0.0058074 | 0.0142075 | 85.68360% |
| 351 → 387 | neighbor | 0.99987686 | 0.0064389 | 0.0143118 | 83.16620% |
| 387 → 423 | first | 0.99991065 | 0.0051621 | 0.0123314 | 85.08915% |
| 387 → 423 | neighbor | 0.99990551 | 0.0057314 | 0.0124955 | 82.61850% |

The archived eigenvectors are real arrays of centered Fourier
coefficients. We pad the smaller unit vector with zeros and choose its
sign to minimize Euclidean distance. The squared distance equals
2 × (1 − |cos θ|), or equivalently the sum of
squared changes on retained coefficients and in the new outer strips.
Comparing the two calculations checks array placement and normalization.
The fraction in the outer strips measures the last step only. A high
overlap does not imply that these are the two leading modes of the
full spectrum.

## Prospective test

| Mode | Prediction | Measured | Relative miss | Inside band | Bands overlap | Projected change to limit |
|---|---:|---:|---:|---|---|---:|
| first | -3.86662609e-7 | -3.86693058e-7 | 0.00787% | no | no | 0.63748% |
| neighbor | -2.12122708e-6 | -2.12133909e-6 | 0.00528% | no | no | 0.81169% |

The [inverse-N prediction](BRESSLOFF_SPATIAL_TAIL.md) used the five
earlier grids from N243 to N387. Its report is checked by SHA-256
after normalizing line endings. We compare the measured point with
the original heuristic band, then allow for the integration radius of
the new rate as well. The last column uses the original fitted limit
and the measured N423 rate as denominator. These forecasts give no
guarantee on the total remaining change. The finite-band estimates
also omit stationary error, roundoff and angular truncation.

## Reproduce

Extract the [snapshot inputs](BRESSLOFF_FIGURE38_120.md) before running.
The code checks hashes, shift, parameters and sampling before recomputing
the two N423 integration estimates. The N351 and N387 estimates come
from the earlier report.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_step.py --root . --out replay/spatial-step.json
python -m unittest discover -s tools -p test_bressloff_spatial_step.py
```
