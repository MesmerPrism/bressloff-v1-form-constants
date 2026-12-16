# Figure 38 · spatial-tail backtest

This diagnostic uses only pre-423 evidence. It reads the tracked cross/refinement
budget rows at N=243, 279, 315, 351, 387 and the frozen 1.20 spatial-tail
predictions. No N423 measurement, N423 mode result, or future data is read.
Both modes use M=96 and the same field at each N. The normalized evidence hash
and source checks are retained in the JSON report.

## Result

The inverse-N extrapolation is numerically well-conditioned against the source
budgets but is not identifiable as an asymptotic law. The old radius-only input
summary is separate from the propagated fixed-weight fit sensitivity below.
The worst nested hindcast error is entirely the constant baseline. It is `0.255%`
(first) and `0.288%` (neighbor). In contrast, inverse-N hindcast errors span
`0.00347%` to `0.00609%` across both modes. The competing nonconstant power
range reaches `0.03164%`. These are model errors, not integration errors.
Therefore a 0.1% claim is not established by this retrospective test.

The frozen 1.20 inverse-N N423 predictions are retained as the primary
reference.

| mode | frozen N423 prediction | alternative-model spread at N423 | spread at N459 |
| --- | ---: | ---: | ---: |
| first | `-3.86662609e-7` | `1.18184670e-9` | `1.43544662e-9` |
| neighbor | `-2.12122708e-6` | `5.20075212e-9` | `6.94331567e-9` |

The alternatives are a constant limit and power tails with fixed plausible
exponents `p ∈ {0.25, 0.5, 0.75, 1, 1.5, 2}`. The p=1 power result equals
inverse-N on these data. N459 projections are prospective only and are not
measurements.

For every model, the report also propagates each integration-inclusive radius
through the fixed-weight weighted-pseudoinverse influence coefficients. It
reports worst-case `sum(abs(coef)*radius)` for full-window N423, full-window
N459, the asymptote, and the N351/N387 hindcasts. All signed radius endpoint
corners are evaluated independently as a check. For the primary inverse-N fit,
the propagated bounds are shown below.

| mode | N423 | N459 | asymptote |
| --- | ---: | ---: | ---: |
| first | `8.91125e-12` | `1.00549e-11` | `2.58713e-11` |
| neighbor | `3.82935e-12` | `4.62474e-12` | `1.46153e-11` |

These are fixed-weight numerical-input bounds only. They do not include tail
law error, angular confounding, or a future solve.

## Retrospective design

For each mode, N=351 is predicted from N=243,279,315 and N=387 is predicted
from N=243,279,315,351. Each fit is weighted by its integration-inclusive
source radius. The report separates:

- numerical input sensitivity. This is the source-radius magnitude and relative radius.
- propagated numerical input sensitivity. This is the fixed-weight influence bounds and
  independent signed endpoint checks for every prediction and asymptote.
- extrapolation/model error. This is the nested hindcast errors across the constant and
  competing power alternatives;
- angular confounding. This is the available M96/M120 comparisons at N=243 and 279,
  recorded separately and never used in the spatial fit.

Leave-future-out errors are the relevant falsification check. The best-looking
tail at one target is not treated as proof of the asymptotic model. The
identifiability flag is explicitly false.

## Actionable resolution implication

Increasing spatial N reduces the numerical input budget, but a new N alone does
not resolve the model ambiguity. To test a 0.1% target, the next spatial result
should be accompanied by an independently specified tail law or at least one
additional pre-registered N point whose held-out error is below 0.1% for both
modes. Angular resolution should also be checked at the same spatial N because
only N243/N279 angular comparisons are currently available.

## Reproduction

From the repository root, with `tools` on `PYTHONPATH`, run
the following. The status path is relative and executable in the integrated
Figure38-121 layout.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_backtest.py `
  --cross-budget reports/bressloff-cross-budget.json `
  --refinement-budget reports/bressloff-refinement-budget.json `
  --tail-report reports/bressloff-spatial-tail.json `
  --output reports/bressloff-spatial-backtest.json `
  --status Figure38-121/spatial_backtest/status.txt
```

Metadata preserves `calibration_claim_allowed=false` and
`stability_claim_allowed=false`. This is a conditional numerical diagnostic,
not a convergence, continuum, stability, calibration, or proof claim.
