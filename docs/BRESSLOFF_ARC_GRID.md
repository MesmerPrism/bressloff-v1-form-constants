# Do the two 10% solutions survive spatial refinement?

The [grid comparison](../reports/bressloff-arc-grid.json) finds two distinct stationary fields again on 85 × 85 sites. Their separation remains at least 0.746% of the restart field norm under any spatial translation. But both fields move by more than the earlier numerical agreement thresholds when transferred from 81 to 85 sites.

## What survives the first refinement?

| Grid | Lower X/Y | Restart X/Y | Field separation | Minimum after translation¹ | Wave separation | X separation |
|---|---:|---:|---:|---:|---:|---:|
| 81 × 81 | 0.012935 | 0.020208 | 0.919% | ≥ 0.882% | 35.50% | 35.99% |
| 85 × 85 | 0.013305 | 0.019381 | 0.775% | ≥ 0.746% | 30.89% | 31.35% |

¹ The magnitude comparison gives a lower bound. We did not optimize a translation.

At 85 × 85 the projected amplitudes X are 0.002806 and 0.004087. The corresponding full wave magnitudes are 0.002894 and 0.004148. The two paths therefore still differ when the comparison includes the entire angular profile.

## Direct transfers at fixed gain

| Start | Target | Full field change | (1, 0) wave change | X change | Maximum equation residual |
|---|---|---:|---:|---:|---:|
| Lower | 85 × 85 | 0.181% | 2.70% | 2.78% | 9.41 × 10⁻¹⁵ |
| Restart | 85 × 85 | 0.180% | 4.20% | 4.26% | 2.09 × 10⁻¹⁴ |
| Lower | 99 × 99 | 0.562% | 10.01% | 10.27% | 5.16 × 10⁻¹⁵ |
| Restart | 99 × 99 | — | — | — | Newton limit |

The direct lower solution on 99 × 99 sites has X/Y = 0.014416, X = 0.003040 and full wave magnitude 0.003122. The direct restart reached the 12-step Newton limit. That failure leaves the second solution on this grid unresolved by the direct test. A small equation residual measures agreement with the equations on one grid and does not guarantee spatial convergence.

## Going through 85 × 85 sites

The staged lower calculation also reached X/Y = 0.014416 on 99 × 99 sites. Its final step from 85 to 99 changed the full field by 0.523%, the full wave by 7.51% and X by 7.71%. On the final grid, however, the staged and direct lower solutions agreed within 2.0 × 10⁻¹⁵ in relative field norm and 9.6 × 10⁻¹⁴ in relative wave norm. Thus both routes can agree on the final grid while successive resolutions still disagree.

The staged restart also reached the 12-step Newton limit. Neither restart attempt establishes whether a distinct second field exists on 99 × 99 sites. These tests concern stationary solutions. They leave stability and the limiting number of solutions as spatial resolution increases open.

## What changed between calculations

The [path comparison](../reports/bressloff-paths.json) found two stationary fields on an 81 × 81 grid at the same gain. Both calculations used 48 orientations, the finite angular kernel, logistic bias 0.01 and one periodic cell with 120° reciprocal basis. The relative excess gain μ/μc − 1 was 0.10 throughout the spatial test.

The **lower** field came from following the solution from 8% to 10% on the 81 × 81 grid in increments of 0.25 percentage points. The **restart** field came from holding the gain at 10% while refining from 45 through 63 to 81 sites per spatial coordinate. The labels identify the starting paths. Either correction can land on a different solution.

The [spatial test](../tools/bressloff_arc_grid.py) takes each 81 × 81 field directly to 85 × 85 and independently to 99 × 99. Fourier interpolation preserves the retained amplitudes, phases and all 48 orientations. We correct the full sampled nonlinear equation at the target gain with inversion fixing the position and check the unprojected equation residual. We never prescribe a target amplitude ratio. In a separate control we also transfer each corrected 85 × 85 field to 99 × 99.

## How to read the errors

X is the projection onto the critical angular eigenvector of spatial wave (1, 0). Y is the mean of the other two critical projections. The full (1, 0) coefficient is a vector of 48 complex values, one per orientation. The reported wave magnitude is its root mean square. The wave error uses the norm of the **vector difference**, so two different angular profiles with equal magnitude can still disagree.

The report keeps the [endpoint comparison](../reports/bressloff-endpoint.json) thresholds of 0.1% for the whole field, 1% for the full (1, 0) coefficient and 1% for X. Passing all three is a numerical agreement check on a given pair. For a spatial refinement we interpolate the coarser solution to the finer grid and divide each difference by the corresponding finer-grid norm. For the two paths on a single grid the restart solution supplies the denominators. For direct and staged transfers of the same starting field, the staged solution supplies the denominators.

A spatial translation multiplies every spatial Fourier coefficient by a unit complex phase. For each orientation and frequency the absolute difference in magnitudes is a lower bound on the difference after any such phase change. The relative norm of these magnitude differences therefore bounds how close the two complete fields can become under any translation. This bound uses every spatial frequency. Below 10⁻¹² relative field difference we report zero as the conservative lower bound because rounding can dominate the estimate.

## Reproduce the test

Use the [Python dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions) from the repository root.

```powershell
python tools/bressloff_arc_grid.py --out "$env:TEMP\bressloff-arc-grid.json"
Get-FileHash "$env:TEMP\bressloff-arc-grid.json", reports/bressloff-arc-grid.json
python -m unittest discover -s tools -p test_bressloff_arc_grid.py
```

By default the generator rebuilds both 81-site solutions from the earlier path calculation. To reuse locally regenerated full fields, add `--states` followed by the directory containing `lower.npy` and `restart.npy`. Both routes check the field shapes, inversion center, equation residuals, amplitudes, wave magnitudes, reflection errors and paired distances against the archived report before correcting on either finer grid. The report stores numerical summaries only.
