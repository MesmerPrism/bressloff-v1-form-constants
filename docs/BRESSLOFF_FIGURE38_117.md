# Figure 38 · Where the families approach and why the weak rate changes

**15 December 2026 · Research snapshot 1.17**

The closest new equal-gain comparison still leaves **42.815% to 42.817%**
relative RMS distance after optimizing translations and lattice symmetries.
At higher gains the families move farther apart at each new sample.
These tests leave open an indirect connection or an approach elsewhere.
They concern the [reconstructed model](BRESSLOFF_FIGURE38.md). They cannot
identify the numerical state used by the original authors.

The stability calculation also shows why the equilibrium must be solved
again at every resolution. With one field held fixed, adding frequencies
turns a decaying trial into a growing one. Correcting the field changes
the sign back. [The previous comparison](BRESSLOFF_FIGURE38_116.md)
used separate equilibria at each resolution.

## Equal-gain comparisons

The [lower-gain study](BRESSLOFF_POSITIVE_MATCH.md) compares the switched
roll-derived field with an unequal, positive-product solution on the
other side of the symmetric hexagon. Both fields were corrected at
each gain. We divided by the RMS of the positive-product field.
The four original comparisons agree at N25 and N31 to within 3 × 10⁻⁸
in their upper distance estimates. The closer tests use N31.

| Gain above onset | Relative RMS distance, outward rounded |
|---:|---:|
| 0.927599% | 42.843% to 42.845% |
| 1.041486% | **42.815% to 42.817%** |
| 1.155373% | 42.844% to 42.846% |
| 1.437659% | 43.047% to 43.049% |

The new samples reveal a shallow dip. The distance intervals at 0.927599% and 1.155373% overlap.
The extra sample between them lies strictly below both intervals. This
locates the closest **sample**, leaving the continuous minimum unknown.

At higher gains the [paired continuation](BRESSLOFF_BRANCH_TANGENTS.md)
resumes the N45 solutions from 1.16. Here the denominator is the RMS
of the reverse, hexagon-side solution. The two tables refer to different
segments of that family and do not trace a single continuous distance curve.
All five new pairs passed the 5N and 7N stationary residual checks.
Recomputing the [alignment](BRESSLOFF_ORBIT_DISTANCE.md) on a 1,536-grid
gave intervals consistent with the 1,024-grid results below.

| Gain above onset | Relative RMS distance, outward rounded |
|---:|---:|
| 15.593685% | 63.786% to 63.789% |
| 16.093338% | 63.971% to 63.974% |
| 16.593012% | 64.149% to 64.151% |
| 17.092706% | 64.319% to 64.322% |
| 17.592417% | 64.483% to 64.486% |

The [one-cell spectra](BRESSLOFF_SECONDARY_MODES.md) on the switched
family show two growing modes and two translation modes among the
eight returned at each of four gains from 10% through 17.592417%.
The largest measured growth rate fell from about 0.00792 to 0.00472.
The closest returned nontranslation rate stayed negative at all four
samples. A crossing between samples or in another sector remains possible.

## Why the frozen field can give the opposite sign

For the hexagon-side solution at 96 orientations, the
[fixed-direction comparison](BRESSLOFF_FROZEN_TRANSFER.md) uses one
oblique Bloch shift throughout. Both endpoint values agree with the
[1.16 eigenvalue calculations](BRESSLOFF_ANGULAR_POLISH.md) to within 10⁻¹³.

| Change from previous row | Growth quotient |
|---|---:|
| N243 field, test vector and response band | −3.88474 × 10⁻⁷ |
| Widen only the response band to N279 | +1.88254 × 10⁻⁶ |
| Substitute the corrected N279 field | −3.00652 × 10⁻⁵ |
| Substitute the N279 test vector | −3.87913 × 10⁻⁷ |

The intermediate values are trial quotients. The lifted N243 field is
not known to be stationary in the larger space. Substituting it for the
corrected field could reverse the interpretation of a stability test.

The [omitted-mode estimate](BRESSLOFF_OMITTED_MODES.md) gives negative
response energy, corresponding to positive trial growth, when all
spatial response frequencies return at either frozen field. An
[independent full convolution](BRESSLOFF_TAIL_CONVOLUTION.md) reproduced
the two norms on both grids within 2 × 10⁻¹⁷. That empirical agreement
checks the computation. The analytic tail estimates are much looser.

## How much changes on the 315 grid?

The [N315 stationary solve](BRESSLOFF_SPATIAL_FIELD.md) changes the
interpolated N279 field by **0.01824% relative RMS** at fixed angular
resolution. An [independent calculation](BRESSLOFF_FIELD_RECHECK.md) found
a maximum stationary residual of 2.62 × 10⁻⁴ for the interpolated field.
After correction, both 3N and 5N response sampling give residuals below
10⁻¹². The change in the field is small, yet the weak rate still moves
by more than the 0.1% benchmark.

| Retained spatial grid | Orientations | Weak rate | Change relative to finer rate |
|---|---:|---:|---:|
| N243 | 96 | −3.884741 × 10⁻⁷ | — |
| N279 | 96 | −3.879126 × 10⁻⁷ | 0.1448% |
| N315 | 96 | −3.874884 × 10⁻⁷ | **0.1095%** |

For the [N315 mode](BRESSLOFF_SPATIAL_PAIR.md), the normalized overlap
with the zero-extended N279 vector is 0.99978. At the sampled quadrature,
the residual-based interval for the last change is 0.1085% to 0.1104%.
Including the [continuous integration allowances](BRESSLOFF_MODE_TRANSFER.md)
widens it to **0.1071% to 0.1119%**. Each residual bounds the distance
to some eigenvalue on a fixed band. The overlap supports comparing the
modes across grids, without proving uniqueness or spectral ordering.
The intervals exclude stationary-field error and truncation outside each band.

The neighboring N315 mode decays at −2.12703 × 10⁻⁶. Its overlap
with the N279 mode is 0.99978. The original N279 solver residual leaves
the grid comparison inconclusive. The [neighboring-mode recheck](BRESSLOFF_NEIGHBOR_BUDGET.md)
reduces that residual by four orders of magnitude. The sampled rate
change is 0.14061%, with an interval of 0.14037% to 0.14085%, also above
the 0.1% benchmark. This second interval includes solver error only.

## What remains open

Within the **retained** N243 and N279 bands, the
[two-mode calculation](BRESSLOFF_MIXED_PLANE.md) bounds response energy
away from zero for all complex mixtures of the two selected low projections
and every retained high-frequency completion. The lower margins exceed
3.60 × 10⁻⁷. The omitted-mode test enlarges the space beyond that band,
so these results are compatible.

A separate [analytic dimension bound](BRESSLOFF_RANK_REDUCTION.md)
reduces the maximum dimension of the nondecaying subspace from 12,030
to 4,676 per shift under ideal spectral and aperture assumptions.
This is an upper bound. It gives no count of actual growing modes.
A continuum conclusion still requires error control for the stationary
field, angular refinement, the remaining directions and their couplings,
and coverage of all Bloch shifts. The numerical estimates use floating-point
arithmetic without directed rounding.

## Reproduction

The linked studies include commands and input provenance. Use NumPy and
SciPy with one BLAS thread per process. Keep the generated input archives
`Figure38-115.zip` and `Figure38-116.zip`, and extract them into directories
of the same names without the suffix. The separate `Figure38-117.zip`
contains the new restart data. For fresh runs use a separate output
directory. Compute the stationary field before its two modes and the
switched continuation before the endpoint spectrum. Run the report checks
from the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
