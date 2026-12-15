# Figure 38 · Research snapshot 1.18

## Where the branches come closest

In the [low-gain comparison](BRESSLOFF_BRANCH_MINIMUM.md), we followed
the switched branch from the roll side and the unequal positive-product
branch from the hexagon side. At equal gain we allowed translations and
all 12 symmetries of the hexagonal lattice. We divided the RMS difference
by the RMS of the positive-product field.

Both finer grids show a shallow minimum near **1.032% above onset**.
The solutions still differ by **42.82%** after alignment. Their product
phases differ by about 1.61 radians. The evidence supports a close
approach relative to neighboring gains, with a large remaining difference
between the fields.

| Excess gain | Relative distance at N45, M48 | Estimated slope |
|---:|---:|---:|
| 1.030% | 42.81666162% | −0.00995 |
| 1.032% | 42.81665067% | −0.00102 |
| 1.032236615% | 42.81665055% | +0.000036 |
| 1.034% | 42.81665751% | +0.00785 |

The [translation bounds](BRESSLOFF_ORBIT_BOUNDS.md) separate 1.032% from
the seven other gains in the initial comparison on N37 and N45. The
additional 1.032236615% row is an optimized estimate from the
[tangent study](BRESSLOFF_ORBIT_TANGENT.md). The signs come from centered
differences with respect to fractional gain excess. Small changes in the
estimated minimum have little effect on the size of the gap.

This tests one possible connection in the [reconstructed model](BRESSLOFF_FIGURE38.md).
A connection elsewhere, including via another branch, remains possible.
The calculation cannot identify the original authors' numerical solution.
The [higher-gain comparisons](BRESSLOFF_FIGURE38_117.md) use a different
reference field and denominator.

## Which rates meet the 0.1% benchmark?

The slowest of the two tracked rates now meets the benchmark for the
latest spatial step. The neighboring rate still moves by more than
0.1%. Increasing the number of orientations at fixed N243 has a much
smaller effect on both. All four finer rates remain negative at this
one nonzero Bloch shift.

| Change | First rate, relative change | Neighbor, relative change |
|---|---:|---:|
| 96 → 120 orientations at N243 | 0 to 0.00285% | 0 to 0.00039% |
| 315 → 351 sites per axis at M96 | **0.08190% to 0.08762%** | **0.10939% to 0.11013%** |

These [error intervals](BRESSLOFF_REFINEMENT_BUDGET.md) include solver
residuals and numerical integration of the response slope and aperture
within the retained bands. They leave out uncertainty in the stationary
field and omitted frequencies. Each comparison uses the finer absolute
rate as denominator.

* The [N351 field](BRESSLOFF_SPATIAL_351.md) and [M120 field](BRESSLOFF_ANGULAR_120.md)
  each satisfy the stationary equation to below 1e-12 on both 3N and 5N
  response grids. Their relative RMS corrections from interpolated data
  are 0.01389% and 0.0000348%, respectively, using the finer fields.
* The [N351 mode calculation](BRESSLOFF_SPATIAL_MODES_351.md) finds
  overlaps above 0.9998 with the N315 vectors. The
  [N243 neighboring mode](BRESSLOFF_NEIGHBOR_243.md) provides the refined
  M96 reference for the [M120 mode comparison](BRESSLOFF_ANGULAR_MODES_120.md).
  The projected neighbors also pass checks against the original Jacobian.

## What would change the conclusion?

A further spatial step at M96 would test whether the neighbor drops below
0.1% and the first rate stays there. An M120 comparison on a finer spatial
grid would test interaction between the two refinements. A continuum
stability claim still needs control of the equilibrium error, omitted
modes, spectral ordering and the remaining Bloch shifts including the
translation limit. The rates above describe two measured modes.

For the branch question, comparing at finer angular resolution would test
the persistent phase difference. A demonstrated connection would require
tracking a continuous path between the branches. Local distance estimates
cannot decide whether a path exists elsewhere.

## Reproduction

Extract the four generated data archives `Figure38-115.zip` through
`Figure38-118.zip` into directories named after each archive without
the suffix. They are separate from the code package. For a fresh run,
keep the supplied arrays separate from new outputs. The published hashes
identify the measured inputs. A different numerical backend may change
the last digits and hashes.

* For the branch study, run the three original pairs followed by the
  five additional pairs. The alignment and derivative studies use these
  stored fields and the N31 restart data.
* For the mode calculations, correct the stationary fields first. Use the
  N243 reference calculation before its M120 comparison. For each pair
  solve the first mode before projecting it out for the neighbor. The
  [combined report](BRESSLOFF_REFINEMENT_BUDGET.md) checks data provenance.
* Run the focused regression checks from the repository root with NumPy
  and SciPy installed.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
