# Figure 38 · What turns at low gain, and what remains stable?

The [previous comparison](BRESSLOFF_FIGURE38_120.md) followed the
unequal solution past the hexagon, checked two complete finite spectra
and tested a forecast on a finer spatial grid. Here we return to the
turn on the other side of the hexagon and ask how far the stability
evidence reaches beyond individual samples.

## A local turn on the branch that returns to the hexagon

On the way back from the corrected 10% pattern, gain reaches a minimum
near **0.0640494% above onset** before returning to the symmetric
hexagon near 0.070973%. X is the distinct wave amplitude and Y the
mean of the other two. Three checks support a local saddle-node
bifurcation on this unequal, positive-product family.

* At 48 orientations the [shape-mode zero](BRESSLOFF_FOLD_REFINEMENT.md)
  lies between X/Y = 0.67973828 and 0.67973975 on both the 19- and
  25-site grids. The gain minimum estimated independently from a
  quadratic fit is at 0.67973881.
* On the 25-site grid the [72-orientation check](BRESSLOFF_FOLD_ANGULAR.md)
  retains opposite signs at those same endpoints. The check also
  passes when we hold the earlier wavenumber fixed.
* The [local expansion](BRESSLOFF_FOLD_NORMAL_FORM.md) gives a nonzero
  response to gain and a nonzero quadratic term along the mode. These
  predict a coefficient of 0.00075969 for the squared displacement in
  X/Y. Fitting the gains gives 0.00076019, a difference of about 0.066%.

The evidence concerns one turn of a single family. It leaves open a
connection to the switched family from the roll and does not establish
the identity of the entire line in [the schematic](BRESSLOFF_FIGURE38.md).

## How much damping is there beyond the two translations?

At 10% above onset on a single cell, translations account for the two
near-zero modes. We measure the next decay rate as a positive number
when the perturbation decays. The [two-sided estimates](BRESSLOFF_SCHUR_GAP.md)
use the complete Schur reduction for a lower bound and three
reconstructed perturbations for an upper bound. An independent
[eigenvalue calculation](BRESSLOFF_GAP_SCAN.md) tracks the gap on three grids.

| Spatial width | Conditional interval for third decay rate | Direct estimate |
|---|---:|---:|
| 15 | 0.0026094 to 0.0030445 | — |
| 21 | 0.0010902 to 0.0012639 | 0.00126378 |
| 27 | — | 0.00203447 |
| 33 | — | 0.00151027 |

The direct N21 estimate lies within the interval. The rate changes
nonmonotonically as we retain more frequencies. The N21 upper bound
is below the 0.0015 gap assumed for a [different 99-site calculation](BRESSLOFF_FILTER.md).
These tests have 96 orientations and a resolution-dependent aperture
rule. They cannot decide the assumption on the 48-orientation grid.

## A neighborhood around a nonzero shift

For a fixed field the Bloch shift specifies how a perturbation changes
phase between adjacent cells. We center on (0.0090037552, 0.0040176761)
and measure radius in the Euclidean norm of those two coordinates.
A [whole-matrix estimate](BRESSLOFF_SCHUR_PATCH.md) gives a positive
quadratic form out to radius 0.000001348 on N15.

Treating the two slow directions separately gives a much larger
[conditional radius on N15](BRESSLOFF_SCHUR_WINDOW.md) of 0.0002453.
The [N21 repeat](BRESSLOFF_WINDOW_REFINEMENT.md) gives 0.0002225.
Each calculation includes six direct checks of perturbed matrices.
These neighborhoods cover a small part of the phase plane. They do
not reach zero shift. All bounds use floating-point inputs, sampled
equilibria and finite spatial and angular bands. Neither an exact
equilibrium nor continuum stability follows.

## What did the extra spatial sample tell us?

The [earlier-grid tests](BRESSLOFF_SPATIAL_BACKTEST.md) predict the
351- and 387-site results using only smaller grids. The inverse-N
model missed by 0.0035% to 0.0061%. The largest misses came from
the constant baseline.

At N423 the [seven forecasts](BRESSLOFF_FORECAST_SCORE.md) include
six distinct power laws and the constant baseline. The inverse-N model
missed by 0.00787% and 0.00528%. Both misses are small compared with
0.1%, yet exceed the sum of input sensitivity and estimated measurement
error. The same stricter check fails for every candidate on both rates.
The data support no particular limiting rate at that precision.
The N459 predictions remain untested.

## Replay

Extract the generated archives `Figure38-115.zip` through `Figure38-121.zip`
to directories of the same names without the suffix, beside `tools` and
`reports`. Use the archived fields for checks that require exact hashes.
The studies above give the individual commands. Run the package checks
with one BLAS thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
