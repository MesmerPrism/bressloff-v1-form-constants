# Figure 38 · Research snapshot 1.19

## How much does resolution change the result?

The [1.18 study](BRESSLOFF_FIGURE38_118.md) left one of two measured
rates above the 0.1% sensitivity benchmark. We now have a further spatial
step and a second comparison of 96 and 120 orientations. The rate calculations
use the same nonzero Bloch shift. N counts retained sites per spatial axis.
M counts orientations. Each rate comes from a field corrected at its own
resolution.

**Both rates now pass the 0.1% benchmark on the latest spatial step.**
At 96 orientations, increasing N from 351 to 387 changes the first
rate by 0.0670% and the neighbor by 0.0874%. The finer rates are
−3.86901 × 10⁻⁷ and −2.12284 × 10⁻⁶ per unit model time. Even the
upper estimates in the last row stay below 0.1%. This measures the
change over one step. The remaining distance to a continuum limit
could be larger.

| Change | First rate | Neighbor |
|---|---:|---:|
| M96 → M120, N243 | 0.00000% to 0.00285% | 0.00000% to 0.00039% |
| M96 → M120, N279 | 0.00000% to 0.00264% | 0.00000% to 0.00040% |
| N243 → N279, M96 | 0.14284% to 0.14668% | 0.18440% to 0.18516% |
| N243 → N279, M120 | 0.14142% to 0.14809% | 0.18439% to 0.18517% |
| N351 → N387, M96 | 0.06422% to 0.06975% | 0.08713% to 0.08773% |

These are relative changes with the finer rate magnitude as denominator.
The intervals include the solver residual and integration error on finite
bands. The [full comparison](BRESSLOFF_CROSS_BUDGET.md) also tests the
interaction of the two refinements. Within those error estimates we cannot
distinguish the angular change at N243 from the angular change at N279.

The [N279 M120 field](BRESSLOFF_ANGULAR_279.md) closes the four combinations
of N243 and N279 with M96 and M120. The [two modes](BRESSLOFF_ANGULAR_MODES_279.md)
change very little with the extra orientations. The
[N387 field](BRESSLOFF_SPATIAL_387.md) and [its two modes](BRESSLOFF_SPATIAL_MODES_387.md)
extend the spatial comparison at M96. The two measured rates remain
negative in all comparisons. Other modes and shifts could behave differently.

## Do the two solutions meet?

Near 1.032% above onset, the [comparison across orientations](BRESSLOFF_BRANCH_ANGULAR.md)
still finds a relative RMS difference of **42.82%** after translations
and lattice symmetries. All six combinations of N37 and N45 with M48,
M60 and M72 put the central sample below both flanks at 1.030% and 1.034%.
On N45, matching the M48 wavenumber and absolute gain at M72 preserves
the gap and the approximately 1.612-radian difference in triad product
phase. This tests the shallow local approach identified in 1.18.

At higher gain, a [new midpoint](BRESSLOFF_BRANCH_CROSSING.md) puts the
switched and reverse solutions **64.15%** apart at about 16.593% above
onset. The denominator here is the reverse solution's RMS. The low-gain
calculation uses the positive-product field's RMS. These are separate
comparisons. The midpoint satisfies the 5N and 7N stationary checks.
At 3N the residual is of order 1e-8, large enough to complicate interpreting
near-zero translation rates.

The [two decaying modes](BRESSLOFF_PAIR_ROTATION.md) ranked fifth and
sixth illustrate why tracking rates by rank alone can mislead. Matching
the endpoints by overlap exchanges their labels. At four additional gains
from 16.663% to 17.093%, the individual vectors turn within a plane that
moves little. At 17.093%, the first vector's absolute cosine with its
midpoint counterpart has fallen to 0.733. The largest principal angle
between the two planes is only 0.0425 radians or less. The smallest
sampled gap in this refinement is about 2.19 × 10⁻⁵. Both rates stay
negative, near −0.0013. This suggests rotation of two nearby modes.
It leaves crossings between sample points open and gives no evidence
of a new branch through a zero of either rate.

## What remains of the continuum question?

The [joint lattice count](BRESSLOFF_SHIFT_COUNT.md) lowers the bound from
4,676 to **4,480 directions per shift** under the
[ideal operator assumptions](BRESSLOFF_RANK_REDUCTION.md). The bound is
sharp for the two-disk count. A single shift, (19/128, 109/128), attains
it at the model wavenumber. Two independent integer calculations agree.
It bounds the dimension of the remaining coupled sign test.
It gives no count of growing modes.

The equilibrium error, untested shifts, the limiting translation modes
and coupling to omitted frequencies still matter. A connection through
another branch also remains possible. None of these diagnostics identifies
the numerical state used for the published [Figure 38](BRESSLOFF_FIGURE38.md).

## Replay

Extract the generated archives `Figure38-115.zip` through `Figure38-119.zip`
into directories named after each archive without the suffix, beside
`tools` and `reports`. These data are separate from the code archive.
Use fresh output directories for new calculations. Keep the archived
inputs when replaying a downstream study, since the hash checks identify
specific numerical files.

The field solvers precede their mode calculations. Run the first vector
before deflating it for the neighbor. The cross-resolution analysis uses
the resulting reports and arrays. The low-gain comparison starts from the
1.18 fields. The higher-gain study uses the 1.17 branch endpoints and its
midpoint supplies the next mode comparison. The lattice count needs no
field data.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
