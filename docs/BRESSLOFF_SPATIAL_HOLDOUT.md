# Figure 38 · N459 spatial holdout

This out-of-sample test uses N459 predictions fixed in version 1.21.
It reads the [scorecard](BRESSLOFF_FORECAST_SCORE.md) and
[backtest](BRESSLOFF_SPATIAL_BACKTEST.md) reports, then compares them
with a spatial-step report containing rows `423-first`,
`423-neighbor`, `459-first`, and `459-neighbor`. No N459 output is used to
construct or refit a forecast.

## What did the forecasts get right?

For each mode, six forecasts came within 0.1% of the measured rate.
The constant prediction missed by 0.31748% for the first mode and
0.27732% for the neighbor. The smaller numerical allowance combines
the observed integration radius and the propagated sensitivity of
the prediction to its inputs. **None of the 14 predictions fell
within that allowance.**

| Mode | Closest prediction | Relative miss | Miss divided by allowance |
|---|---|---:|---:|
| First | N⁻¹·⁵ correction | 0.010829% | 3.00 |
| Neighbor | N⁻¹ correction | 0.010407% | 27.35 |

These are retrospective rankings on one grid. They do not identify
the asymptotic power or bound the remaining discretization error.

## Frozen inputs and guards

The loader requires these LF-normalized SHA256 values:

- forecast score: `686b081e854c5790d51caef26caef1eead4a824b832de2509fa75c77d584ffac`
- spatial backtest: `7f331694b33600d6ec16082ed4dcde0cdf65e3a47128cf8a91e0f892fda71bee`

It also requires the restrictive claim metadata, the seven unique model names
`constant`, `power_p0.25`, `power_p0.5`, `power_p0.75`, `inverse`,
`power_p1.5`, and `power_p2`, and exact preservation of their frozen N423 and
N459 values. The duplicated p=1 entry is represented only as `inverse`.

The input must contain exactly the four required rows. Each row must
have the expected N, `m=96`, finite rate and nonnegative integration-inclusive
radius, and a nonempty `field_sha256`. First and neighbor must share one field
hash at each N. The 423 rows are consistency anchors only; they are never used
for fitting.

## N459 scoring

For each mode and frozen model, the score records the N459 estimate, signed
miss, absolute and relative miss, observed radius, propagated fixed-weight
N459 input sensitivity, and the sum of those two radii as a diagnostic
compatibility allowance. Compatibility is only the heuristic

`abs(signed miss) <= observed radius + propagated input sensitivity`.

It is not a confidence interval, calibration claim, stability claim, or proof.
The score is a descriptive point comparison against one future observation.

The response section compares the direct adjacent change 423→459 with the
cumulative change 351→459. It reports the measured response, radius sums, and
per-model predicted response misses. These comparisons share observations and
are not independent evidence.

## Reproduction

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_holdout.py `
  --forecast reports/bressloff-forecast-score.json `
  --backtest reports/bressloff-spatial-backtest.json `
  --spatial-step-459 reports/bressloff-spatial-step-459.json `
  --output reports/bressloff-spatial-holdout.json `
  --status Figure38-122/spatial_holdout/status.txt
```

The report preserves
`calibration_claim_allowed=false` and `stability_claim_allowed=false`, and
states that N423/N459 are not fit inputs.
