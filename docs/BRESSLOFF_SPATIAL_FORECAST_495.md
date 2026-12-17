# Figure 38 · Forecasting the next two decay rates

We froze seven forecasts for each of the two slow modes before measuring
either rate at 495 sites. The inputs are the M96 estimates at widths
243, 279, 315, 351, 387, 423 and 459, all at the same nonzero shift. The
[previous forecast test](BRESSLOFF_SPATIAL_HOLDOUT.md) found that the
prediction errors at 459 sites exceeded the propagated numerical allowances
for all seven models. That discrepancy motivates a second test.

## What the inverse-width model predicts

We kept the primary model from the previous test. It fits the signed rate
as a constant plus a term proportional to 1/N. The table shows both its
prediction for the next measurement and its mathematical limit as N grows.

| Mode | Prediction at 495 | Input uncertainty | Model limit | Input uncertainty at limit |
|---|---:|---:|---:|---:|
| First | −3.86343131 × 10⁻⁷ | 7.16 × 10⁻¹² | −3.84305581 × 10⁻⁷ | 1.82 × 10⁻¹¹ |
| Neighbor | −2.11884273 × 10⁻⁶ | 4.77 × 10⁻¹² | −2.10437810 × 10⁻⁶ | 1.43 × 10⁻¹¹ |

For the first mode the predicted step from 459 to 495 sites is about
0.047% of the predicted rate at 495. For the neighbor it is about 0.060%.
Both changes fall below the 0.1% comparison threshold. Yet the distances
from the predictions to the fitted limits are **0.530% and 0.687%** of
those limits. Even a small measured step would leave the remaining
spatial error open.

## How much depends on the model?

The alternatives fit a constant or a constant plus a term proportional
to N raised to a fixed negative power. The six exponents are −0.25,
−0.5, −0.75, −1, −1.5 and −2, including the primary model. The range
of predictions at 495 is 1.19 × 10⁻⁹ for the first mode and 6.60 × 10⁻⁹
for the neighbor. The ranges of their fitted limits are wider, at
1.23 × 10⁻⁸ and 8.51 × 10⁻⁸. These ranges describe the choice of model.
They have no assigned probability coverage.

Each least-squares row is divided by its numerical radius. We propagate
the input radii through the absolute values of the fixed fit coefficients.
This accounts for numerical input error under the specified weights. It
leaves uncertainty in the form of the model unresolved. The separate
±0.1% sensitivity test scales every input rate together.

For each model we predicted 423 and 459 using only the preceding grids.
We retained every model regardless of its prediction error. As a control,
refitting through 387 reproduced the earlier two-step predictions at
459 for all 14 cases within an absolute tolerance of 2 × 10⁻¹⁸.

## Reproduction

The [forecast report](../reports/bressloff-spatial-forecast-495.json)
records the four input reports and their SHA-256 digests after line-ending
normalization. Reproduce it from the repository root with the Python
dependencies in the [reproduction guide](BRESSLOFF_REPRODUCTION.md).
No field or mode arrays are needed.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_forecast_495.py --repo . --output reports/bressloff-spatial-forecast-495.json
python -m unittest discover -s tools -p 'test_bressloff_spatial_forecast_495.py' -v
```
