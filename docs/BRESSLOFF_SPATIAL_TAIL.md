# Figure 38 · tracked M96 spatial-tail diagnostic

This report uses only the tracked generated integration budgets:
`reports/bressloff-cross-budget.json` rows `243-96-{first,neighbor}`,
`279-96-{first,neighbor}`, `351-96-{first,neighbor}`,
`387-96-{first,neighbor}`, and `reports/bressloff-refinement-budget.json`
rows `315-{first,neighbor}`. These are five equally spaced values of N
(243, 279, 315, 351, 387). Each row supplies `rate`, integration-inclusive
`radius`, and `residual`.

The loader checks q, mu, bias, shift, M=96, finite positive radii, and the
shared field SHA256 between first and neighbor at every N. The normalized
selected source data hash is:

`c244452a1a4f45bc4d7890083dd387aeca310d3424c686af2c9225e9cb251e60`

No external sidecar report, private source, N423 mode, or eigenvalue solve is
used by this tool.

## Predefined primary prediction

The primary model is fixed before any N423 result exists: inverse-N weighted
least squares over all five points. At N=423 it predicts:

| rate | primary estimate | source-budget interval | remaining change from N387 |
| --- | ---: | ---: | ---: |
| first | `-3.86662609e-7` | `[-3.86670804e-7, -3.86654414e-7]` | `+2.38472971e-10` |
| neighbor | `-2.12122708e-6` | `[-2.12127308e-6, -2.12118108e-6]` | `+1.61410377e-9` |

The intervals are source-radius/fit-residual envelopes, not confidence
intervals. They are prospective and falsifiable, not convergence proofs.

## Competing tails and asymptotic sensitivity

The report fits constant, inverse-N, and bounded-exponent power tails. For each
model it records both the finite remaining change `f(423)-f(387)` and the
asymptotic remainder `f(infinity)-f(423)`:

| rate/model | N387 → N423 | N423 → asymptote |
| --- | ---: | ---: |
| first / constant | `-8.49380290e-10` | `0` |
| first / inverse | `+2.38472971e-10` | `+2.43465420e-9` |
| first / power | `+2.38472971e-10` | `+2.43465420e-9` |
| neighbor / constant | `-3.14441420e-9` | `0` |
| neighbor / inverse | `+1.61410377e-9` | `+1.71065845e-8` |
| neighbor / power | `+1.61410377e-9` | `+1.71065845e-8` |

Power exponents are selected from a bounded grid; on these data the selected
power exponent is 1, so its estimate coincides with inverse-N. That agreement
is a result to report, not evidence that either asymptotic form is proved.

Out-of-sample hindcasts use at least three smaller points: N=351 is predicted
from 243, 279, 315, and N=387 from 243, 279, 315, 351. Fit-start sensitivity
(243 versus 279) and integration-allowance sensitivity (0, 1e-11, 5e-11) are
included in the JSON report.

## Scoring API

Score the predefined primary forecast later without refitting:

```python
from tools.bressloff_spatial_tail import score_observation

score_observation(
    estimate=-3.8666260864614196e-7,
    interval=[-3.866708036869223e-7, -3.8665441360536164e-7],
    observed=n423_first,
)
```

The API rejects NaN, infinity, reversed intervals, and malformed intervals.
It returns signed error, absolute error, and interval status. It does not
silently score invalid future observations.

## Reproduction

From the repository root, set the external checkpoint path for the current
worker and run:

```powershell
$env:BRESSLOFF_TAIL_STATUS='Figure38-120/spatial_tail/status.txt'
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_tail.py `
  --cross-budget reports/bressloff-cross-budget.json `
  --refinement-budget reports/bressloff-refinement-budget.json `
  --output reports/bressloff-spatial-tail.json `
  --status $env:BRESSLOFF_TAIL_STATUS
```

The report retains `calibration_claim_allowed=false` and
`stability_claim_allowed=false`. It makes no continuum, stability, calibration,
or proof claim.
