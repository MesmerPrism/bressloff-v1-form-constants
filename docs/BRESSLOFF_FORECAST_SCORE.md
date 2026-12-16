# Figure 38 · frozen forecast scoring

The [scorecard](../reports/bressloff-forecast-score.json) compares the
[frozen spatial forecasts](BRESSLOFF_SPATIAL_BACKTEST.md) with the
[two measured rates](BRESSLOFF_SPATIAL_STEP.md) at N423. Each forecast
uses only earlier grids. We also check the predictions against the
[original model](BRESSLOFF_SPATIAL_TAIL.md).

## Forecast family and frozen values

The scored family is constant, inverse-N, and fixed power tails with
`p = 0.25, 0.5, 0.75, 1.5, 2`. The p=1 power entry is represented once as
`inverse`. The loader compares the common
constant and inverse values between spatial-backtest and spatial-tail and
stores canonical SHA256 digests for both sets of numeric forecasts. Any drift
fails before scoring.

The scorecard includes nested held-out predictions at N351 and N387 from the
backtest, and N423 observations from rows `423-first` and `423-neighbor` of the
spatial-step report. Each score records signed miss, absolute and relative
miss, observed integration-inclusive radius, and fixed-weight propagated input
sensitivity.

## Observed N423 result

The absolute relative errors of the inverse-N predictions are `0.007874%` for first and `0.005280%`
for neighbor, both below the 0.1% point-error criterion. Their signed misses
are `-3.04496e-11` and `-1.12014e-10`, respectively. The constant
baseline misses `0.27345%` and `0.21904%`, so it fails that criterion in both
modes. The alternate nonconstant powers also have point misses below 0.1% at
N423.

These are descriptive comparisons against one measured N423 result. They are
not confidence coverage claims. Under the stricter radius-consistency rule,
none of the canonical models is compatible at N423 after adding the observed
radius to its propagated fit-input sensitivity. Consequently the compatible
finite-limit subset is empty. This score does not identify an asymptote even
though the inverse point errors are small.

## Compatibility and interpretation

For a model with a finite asymptote, we check the prediction at the
held-out grid against the following criterion.

`abs(signed miss) <= observed radius + propagated input sensitivity`.

This is an explicit radius-consistency heuristic, not a confidence band,
forecast interval, calibration statement, or proof of a model. Spreads are
reported over all canonical models and again after excluding incompatible
models. Finite-limit inference is the min/max/spread of asymptotes among that
compatible subset. Models share the same observations, so comparisons are
descriptive point comparisons rather than independent evidence.

N459 values remain listed as prospective projections and remain untested.

## Reproduction

Run the following command from the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_forecast_score.py `
  --backtest reports/bressloff-spatial-backtest.json `
  --tail-report reports/bressloff-spatial-tail.json `
  --spatial-step reports/bressloff-spatial-step.json `
  --output reports/bressloff-forecast-score.json `
  --status Figure38-121/forecast_score/status.txt
```

The output preserves `calibration_claim_allowed=false` and
`stability_claim_allowed=false`. The report is a descriptive scorecard only;
it does not claim calibration, stability, convergence, or an asymptotic proof.
