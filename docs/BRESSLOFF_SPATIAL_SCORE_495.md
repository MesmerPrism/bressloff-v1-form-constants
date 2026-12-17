# How well did the forecasts predict the 495-site rates?

We tested seven fits for each of the two [measured rates](BRESSLOFF_SPATIAL_MODES_495.md).
The [forecasts](BRESSLOFF_SPATIAL_FORECAST_495.md) used grids up to
459 sites per axis and 96 orientations. Before measuring the new
rates we selected the inverse-width model as the primary fit.

| Mode | Measured signed rate | Absolute error of primary fit, relative to measurement |
| --- | ---: | ---: |
| First | −3.863831 × 10⁻⁷ | 0.01034% |
| Neighbor | −2.119081 × 10⁻⁶ | 0.01126% |

All six varying fits predicted both rates to within 0.1%. The
constant fit missed both. Every forecast error exceeded the sum of
the propagated numerical allowance for the prediction and the
measured mode's independent metric residual. These allowances
exclude uncertainty about which function describes grid dependence.
The separate sensitivity test scales the input rates by ±0.1%.
The extrapolated limits remain model dependent.

## Reproduce the comparison

The scorer reads the two reports, checks the frozen predictions
against the original SHA256 digest and checks the measurement
metadata. It computes signed errors as measurement minus forecast.
For relative errors it divides the absolute difference by the
magnitude of the measurement. A zero measurement gives an undefined
relative error and cannot pass the threshold.

```powershell
python tools/bressloff_spatial_score_495.py --forecast reports/bressloff-spatial-forecast-495.json --actual reports/bressloff-spatial-modes-495.json --out reports/bressloff-spatial-score-495.json
python -m unittest discover -s tools -p "test_bressloff_spatial_score_495.py"
```

The report binds forecast freeze SHA256
`06e7769c503293d7ed549873f36a703adaaa512aff05245aebf0ac44126e02f4`, normalized
forecast SHA256
`6823d869c411b23b2c858b912ef60a5cf780365922d3726ffbc6f2961bb2d082`, and
normalized actual SHA256
`94f591872a211d8764910781dd96284937c3adbefaa482a0518c5d5207975ecb`.
