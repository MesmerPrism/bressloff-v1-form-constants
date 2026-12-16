# Figure 38 · Separating angular and spatial changes

We measured two [slow modes](BRESSLOFF_ANGULAR_MODES_459.md) at a
single nonzero Bloch shift on four grids. We varied the number of
orientations at each spatial width and then the width at each
orientation count. All four grids use the same physical parameters.

## Measured changes

Each change is the absolute rate difference divided by the magnitude
of the rate on the finer grid. The intervals include the solver
residuals and uncertainty from the transfer integration. All entries
are percentages.

| Refinement | First mode | Interval | Neighbor | Interval |
|---|---:|---:|---:|---:|
| 96 to 120 orientations at width 279 | 0.0001183 | 0 to 0.002638 | 0.0000102 | 0 to 0.000394 |
| 96 to 120 orientations at width 459 | 0.0001085 | 0 to 0.001929 | 0.0000129 | 0 to 0.000377 |
| Width 279 to 459 at 96 orientations | 0.35942 | 0.35741 to 0.36143 | 0.46762 | 0.46726 to 0.46798 |
| Width 279 to 459 at 120 orientations | 0.35941 | 0.35705 to 0.36177 | 0.46762 | 0.46722 to 0.46802 |

All four angular intervals include zero and lie below 0.1%.
The four spatial intervals for this wider step lie above 0.1%.
The [shorter step from 423 to 459](BRESSLOFF_SPATIAL_STEP_459.md)
was below 0.1% for both rates at 96 orientations. These comparisons
show why the size of the spatial step matters.

We also subtracted the signed angular increment at width 279 from
the one at width 459. Adding all four uncertainty radii gives an
interval containing zero for each mode. We could not resolve a
dependence of the angular change on spatial width. The intervals
exclude uncertainty in the equilibrium and the unmeasured spatial
tail. They cannot establish continuum convergence or stability.

## Reproduction

The four width-279 rows come from the [earlier comparison](../reports/bressloff-cross-budget.json).
The width-459 controls use the [96-orientation results](../reports/bressloff-spatial-step-459.json).
For the two new integrations the program checks the field and vector
hashes, grid parameters and residuals, including orthogonality of the
neighbor to the first mode. The [report](../reports/bressloff-angular-budget-459.json)
retains the input data and both forms of numerical uncertainty.

Run from the package root with the generated Figure38-123 data
directory alongside tools and reports.

```powershell
python tools/bressloff_angular_budget_459.py --root . --out reports/bressloff-angular-budget-459.json
```
