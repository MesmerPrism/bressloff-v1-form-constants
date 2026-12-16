# Figure 38 · A branch comparison, two sign tests and a spatial forecast

[Snapshot 1.19](BRESSLOFF_FIGURE38_119.md) left three questions open.
Do the unequal patterns meet near the closest observed approach? Can we
test every direction at a given perturbation wave vector? Do the two
slow rates keep changing as predicted on a finer spatial grid?

## Are the two patterns converging to the same field?

The closest approach remains wide. At **1.032229% above onset** the
[matched fields](BRESSLOFF_BRANCH_ZERO.md) differ by **42.81665%**
in relative RMS after lattice symmetries and translations. The sampled
minimum is shallow. The gain that minimizes this distance locally need
not be a bifurcation.

A second way to look for a connection is to ask whether a mode that
changes sign under spatial inversion can become neutral, allowing a
branch with a new phase to emerge. This test removes the two translations
of the pattern. Along the positive-product family where the distinct
critical amplitude X exceeds the other two, the [near-hexagon samples](BRESSLOFF_ODD_ONSET.md)
and [four matched states](BRESSLOFF_POSITIVE_ODD.md) share one control.
Across 12 distinct gains from 0.071934% to 1.719946% above onset the
tracked odd mode decays. No two neighboring samples bracket a sign
change. The [estimated junction](BRESSLOFF_CONNECTION.md) at 0.070973%
is just outside the interval. This leaves open unsampled crossings,
inversion-even directions and other families.

## What changes when every direction is included?

At 10% above onset we start with a corrected stationary field and
consider two perturbations. One repeats the pattern's cell. The other
introduces a small change of phase across each cell, the same weak
Bloch shift used for the fine-grid rate comparisons.

A [small reference problem](BRESSLOFF_SCHUR_REFERENCE.md) checks the
reduction against direct matrices. The [coupled action](BRESSLOFF_SCHUR_ACTION.md)
keeps the first harmonic pair at each spatial frequency and accounts
for the response of the remaining angular harmonics. For the full sign
tests we correct the field using five times the retained spatial width
to sample the response, and check again at seven times the width.

On the [15-site grid](BRESSLOFF_SCHUR_SPECTRUM.md) all 450 reduced
directions have positive sign at the weak shift. On the [21-site grid](BRESSLOFF_SCHUR_REFINEMENT.md)
all 882 do. The complementary block has a positive lower bound in both
calculations. At zero shift each test leaves two unresolved directions
that coincide numerically with the translation plane. Every other
direction has positive sign. The third zero-shift eigenvalue drops from
0.002834 to 0.001184, so the gap size is still sensitive to resolution.

These counts concern the sign of a quadratic form in the sampled
finite model. Its eigenvalues cannot be read as growth rates. The
numerical allowances include complementary solves and diagonalization.
They omit roundoff, equilibrium errors and all transfer to other
resolutions or shifts.

## How well did the spatial forecast work?

We froze a [prediction](BRESSLOFF_SPATIAL_TAIL.md) from five earlier
grids before computing the new rates. The [423-site field](BRESSLOFF_SPATIAL_423.md)
uses 96 orientations and 4,002 aperture nodes. The [two slow modes](BRESSLOFF_SPATIAL_MODES_423.md)
use the same nonzero shift as before. The [step comparison](BRESSLOFF_SPATIAL_STEP.md)
checks both their rates and their Fourier coefficients.

| Mode | N423 rate | Change from N387 with integration error | Forecast miss |
|---|---:|---:|---:|
| First | −3.86693058 × 10⁻⁷ | 0.05114% to 0.05645% | 0.00787% |
| Neighbor | −2.12133909 × 10⁻⁶ | 0.07055% to 0.07106% | 0.00528% |

Both changes are below **0.1%** for the second consecutive refinement.
Both rates are more negative than predicted. The measured intervals
miss the respective forecast bands even after allowing for the
estimated integration errors. The model was accurate to better than
0.01% for this step, but its bands were too narrow. Its projections
for the remaining change are about 0.64% and 0.81%, still well above
0.1%. These projections depend on the assumed inverse-N law.

The absolute cosines between corresponding unit vectors exceed
0.99990. About 85% and 83% of their squared changes come from
frequencies that were outside the previous grid.

A small change over one step cannot bound the sum of all future changes.
These calculations also leave open the identification of the particular
branch drawn in [the published schematic](BRESSLOFF_FIGURE38.md).

## Replay

Extract `Figure38-115.zip` through `Figure38-120.zip` to directories of
the same names without the suffix, beside `tools` and `reports`. Use the
archived inputs for downstream calculations, since the reports verify
specific file hashes. Write new runs to separate directories. The linked
studies give their individual commands and input dependencies.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
