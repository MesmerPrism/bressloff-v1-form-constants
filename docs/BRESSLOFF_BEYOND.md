# Beyond the first continuation cutoff

The [matched endpoint study](BRESSLOFF_ENDPOINT.md) repeats the 6% to 10%
interval at half the original gain step on three grids. It separates the
uncertainty in the full field from changes in the first wave.

The [higher-gain report](../reports/bressloff-beyond.json) follows both positive arms through 21 matched excess gains from 0.015 to 0.15. Neither arm reached an equal hexagon or a roll at the sampled gains. On the small-X arm, the apparent approach to a missing wave depends strongly on spatial resolution. At excess 0.10 the ratio X/Y increases more than fourfold between 33 and 81 sites per spatial coordinate.

The field equations have many stationary solutions. A small residual checks a solution on its own grid. How much it changes when the grid is refined is a separate question, particularly when one of the measured coefficients is small.

## What survives refinement?

Each entry gives **X/Y on the small-X arm** followed by X/Y on the large-X arm. All four grids below use 48 orientations. The 63 × 63 and 81 × 81 calculations restart from the preceding resolution at the same gain.

| Excess gain | 33 × 33 | 45 × 45 | 63 × 63 | 81 × 81 |
|---|---:|---:|---:|---:|
| 0.06 | **0.01504** / 1.88092 | **0.01550** / 1.88238 | **0.01555** / 1.88222 | **0.01555** / 1.88223 |
| 0.10 | **0.00487** / 1.84587 | **0.00807** / 1.86404 | **0.01324** / 1.86061 | **0.02021** / 1.86138 |
| 0.15 | **0.00187** / 1.82607 | **0.00472** / 1.85219 | Small-X solve failed | No check |

At 0.06 the last refinement changes the full fields by 0.0347% and 0.0280% respectively. At 0.10 those changes grow to 1.004% and 0.564%. On the 33 × 33 grid, replacing 24 orientations by 48 changes each full field by less than 0.003% at all three gains. The higher-gain differences are much more sensitive to spatial resolution in this comparison.

At 0.15 on 45 × 45 sites, the small-X field is only 0.392% away from a field missing the entire (1, 0) wave. Changing the grid from 33 × 33 to 45 × 45 changes the field by 2.12%. This calculation cannot establish that the wave disappears as gain rises.

## What counts as a junction?

The [earlier continuation](BRESSLOFF_CONTINUATION.md) stopped after the first step past 0.012 excess gain in each open direction. Here we follow the two positive arms of the finite contoured field on one periodic cell. X is the projection onto the critical angular eigenvector of the (1, 0) wave. Y denotes the mean of the other two critical projections. The small-X arm leaves the earlier calculation with X/Y near 0.016. The large-X arm starts near 1.96.

A vanishing X would mean only that the (1, 0) wave no longer points along its critical angular vector. To test whether the whole wave disappears, we also take the root mean square over orientation of its complex spatial Fourier coefficient. We normalize the transform by the number of spatial sites. Counting the conjugate coefficient as well gives the relative distance to the nearest field without that wave.

The two remaining comparison classes are a roll and an equal-amplitude hexagon. The three critical waves are orthogonal. Let a₁, a₂ and a₃ be the magnitudes of their angular projections, and U the root mean square of the entire field. For a roll at least two critical projections vanish, so the distance is at least √2 times the Euclidean norm of the two smallest magnitudes divided by U. For a hexagon the magnitudes agree. Subtract their mean and multiply the norm of the three differences by √2/U. These lower bounds allow arbitrary phases and higher harmonics. They are necessary tests for a junction, separate from a stability calculation.

Across 126 sampled fields and eight additional fine-grid checks, the bounds exclude a roll within 56.6% of the field norm or equal critical magnitudes within 27.3%. The maximum absolute stationary equation residual is below 4.4 × 10⁻¹⁴.

## Following the same solutions

The [solver](../tools/bressloff_beyond.py) reads the last two points on each arm of the archived 19 × 19, 48-orientation trajectory. Those points give the critical amplitudes and a gain. We recover each full stationary field on the new grid and check its projections. Direct Newton iteration from three waves alone could land on an equal hexagon for the large-X start. Holding X fixed in a preliminary correction keeps the solution on the unequal branch before we correct at the archived gain.

For each new excess gain e = μ/μc − 1, the previous two fields give a secant prediction. Newton iteration corrects the complete spatial and angular field with joint spatial inversion to fix position. A low-rank approximation using the first angular harmonic accelerates GMRES. The residual uses the full unprojected equation with the [finite kernel and shifted logistic response](BRESSLOFF_EXCHANGE.md) at bias 0.01.

The two nominally equal projections need not coincide exactly on finite grids. Reflection about the X wavevector interchanges the other two wavevectors and reverses the angular coordinate. On this grid it sends (i, j, k) to (i, −i−j, −k) with periodic indices. The report records both the amplitude difference and the full difference from the reflected field. We measure refinement by Fourier interpolation to the finer grid, dividing the difference norm by the finer field norm without changing phase or amplitude.

## Limits of this calculation

The earlier continuation used a strict absolute tolerance of 2 × 10⁻⁸ on the difference between the two nominally equal projections. The 25 × 25 exploratory grid exceeded that tolerance near excess 0.034 on the small-X side and 0.044 on the large-X side. To inspect the effect, the present calculation reports the mismatch explicitly and accepts solutions of the original finite-grid equations with unequal projections. This limits how closely the higher-gain results can represent exact reflection symmetry.

At excess 0.15 the small-X restart from 45 × 45 to 63 × 63 sites failed to converge in 12 Newton steps. The routine refinement checks therefore use 0.06 and 0.10. The full curves stop at the chosen cutoff of 0.15. The absence of a match at these samples leaves open other solutions, turns between samples, changes of stability and the eventual endpoints.

## Reproduce the report

Use the [Python dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions) from the repository root.

```powershell
python tools/bressloff_beyond.py --out "$env:TEMP\bressloff-beyond.json"
Get-FileHash "$env:TEMP\bressloff-beyond.json", reports/bressloff-beyond.json
python -m unittest discover -s tools -p test_bressloff_beyond.py
```
