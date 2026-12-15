# Sensitivity of the two slow rates to independent refinements

The [combined calculation](../reports/bressloff-refinement-budget.json)
compares corrected stationary fields at a single nonzero Bloch shift
(0.0090037551544, 0.0040176760801). The shift, wavenumber, gain and bias
are common across rows. The number of retained sites per spatial axis is N
and the number of orientations is M. Each comparison changes only one of
these. We use 0.1% as a sensitivity benchmark.

## Reading the intervals

The central estimate is the absolute rate difference divided by the
absolute finer rate. Given rates a and b with error radii r and s, the
lower and upper estimates are

```text
max(0, |a-b| - r - s) / (|b| + s)
      (|a-b| + r + s) / (|b| - s).
```

The first interval uses residuals in the positive response-slope metric.
The second also allows for spatial integration of the response slope
and the aperture integral within the retained finite bands. The
[transfer calculation](BRESSLOFF_MODE_TRANSFER.md) uses the action
on the stored vector, the 3N to 10N discrepancy, a tail estimate, and
the change in metric. The first M96 N243 entry uses the
[earlier transfer to its polished vector](BRESSLOFF_RATE_BUDGET.md).
The N243 neighbor uses the same 2273 aperture nodes as its solve.
Its separate 2617-node residual check also passed.

Percent intervals are rounded outward. The rates have units of inverse
model time.

| Refinement | Mode | Coarse rate | Fine rate | Sampled change | Including integration |
|---|---|---:|---:|---:|---:|
| M96 → M120, N243 | first | -3.88474117e-07 | -3.88473635e-07 | 0.00000% to 0.00087% | 0.00000% to 0.00285% |
| M96 → M120, N243 | neighbor | -2.13395587e-06 | -2.13395565e-06 | 0.00000% to 0.00022% | 0.00000% to 0.00039% |
| N315 → N351, M96 | first | -3.87488410e-07 | -3.87160254e-07 | 0.08313% to 0.08639% | 0.08190% to 0.08762% |
| N315 → N351, M96 | neighbor | -2.12702926e-06 | -2.12469724e-06 | 0.10949% to 0.11003% | 0.10939% to 0.11013% |

The two targeted rates describe nearby eigenvalues of the linearizations
on the supplied fields. Residuals alone cannot establish that each pair
tracks the same eigenvalue or that no other rate is larger. Each field
is numerically corrected. There is no enclosure of its distance from an
exact equilibrium. Arithmetic uses ordinary floating point. The intervals
exclude angular truncation, omitted spatial frequencies and other shifts.

## Replay

From the repository root with the restart archives extracted as described
in the [overview](BRESSLOFF_FIGURE38_118.md), run

```text
python tools/bressloff_refinement_budget.py --root . --out replay/refinement-budget.json
python -m unittest discover -s tools -p test_bressloff_refinement_budget.py
```

The report matches each new field and vector against its SHA-256 digest.
It reuses the N315 and N351 first-mode integration results in the paired
studies and computes five further transfers. Replaying all five takes
longer than running the unit tests.
