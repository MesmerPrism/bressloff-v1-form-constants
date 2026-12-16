# Comparing spatial and angular changes at one Bloch shift

The [report](../reports/bressloff-cross-budget.json) tracks two slow
rates at the same nonzero shift. Each comparison uses separately corrected
fields. Estimates include numerical integration of the response slope
and aperture on the retained band. They omit stationary error, angular
and spatial truncation, and floating-point rounding error.

| Refinement | Mode | Coarse rate | Fine rate | Solver only | With integration |
|---|---|---:|---:|---:|---:|
| M96 → M120, N243 | first | -3.88474117e-07 | -3.88473635e-07 | 0.00000% to 0.00087% | 0.00000% to 0.00285% |
| M96 → M120, N243 | neighbor | -2.13395587e-06 | -2.13395565e-06 | 0.00000% to 0.00022% | 0.00000% to 0.00039% |
| M96 → M120, N279 | first | -3.87912575e-07 | -3.87912116e-07 | 0.00000% to 0.00105% | 0.00000% to 0.00264% |
| M96 → M120, N279 | neighbor | -2.13002006e-06 | -2.13001985e-06 | 0.00000% to 0.00027% | 0.00000% to 0.00040% |
| N243 → N279, M96 | first | -3.88474117e-07 | -3.87912575e-07 | 0.14463% to 0.14489% | 0.14284% to 0.14668% |
| N243 → N279, M96 | neighbor | -2.13395587e-06 | -2.13002006e-06 | 0.18455% to 0.18501% | 0.18440% to 0.18516% |
| N243 → N279, M120 | first | -3.88473635e-07 | -3.87912116e-07 | 0.14320% to 0.14631% | 0.14142% to 0.14809% |
| N243 → N279, M120 | neighbor | -2.13395565e-06 | -2.13001985e-06 | 0.18454% to 0.18502% | 0.18439% to 0.18517% |
| N351 → N387, M96 | first | -3.87160254e-07 | -3.86901082e-07 | 0.06524% to 0.06873% | 0.06422% to 0.06975% |
| N351 → N387, M96 | neighbor | -2.12469724e-06 | -2.12284118e-06 | 0.08722% to 0.08765% | 0.08713% to 0.08773% |

Rates are per unit model time. Percentage intervals round outward. For
rates a and b and error radii r and s, the lower relative change is
max(0, |a−b|−r−s)/(|b|+s). The upper change is
(|a−b|+r+s)/(|b|−s). We compare these estimates with 0.1%.

## Does the angular correction depend on the spatial band?

For each mode form the signed difference

```text
(rate[279,120] − rate[279,96]) − (rate[243,120] − rate[243,96]).
```

Add the four integration-inclusive radii to bound the uncertainty.
Both intervals include zero. After allowing for uncertainty in the
N279 M120 denominator, the interaction is at most 0.00525% of the
first rate and 0.000757% of its neighbor. This test does not determine
the sign of either interaction. The same calculation would need to be
repeated at higher bandwidth to test whether that behavior persists.

## Inputs and replay

We use the [1.18 budgets](BRESSLOFF_REFINEMENT_BUDGET.md) for N243,
N351 and the [polished first vector](BRESSLOFF_RATE_BUDGET.md) at
N279 M96. Five new transfers use the [existing method](BRESSLOFF_MODE_TRANSFER.md).
Each checks the stored field and vector against the reported hashes.
Independent physical and response-slope metric residuals must be below
1e-11. The deflated neighbor must pass both projected and original
operator checks. Residuals locate nearby eigenvalues. They do not prove
global ordering or continuous identity of the modes.

From the repository root with the [restart data](BRESSLOFF_FIGURE38_119.md)
available, run

```text
python tools/bressloff_cross_budget.py --root . --out replay/cross-budget.json
python -m unittest discover -s tools -p test_bressloff_cross_budget.py
```
