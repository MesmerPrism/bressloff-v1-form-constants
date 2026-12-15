# Figure 38 · A turn in gain connects the second and third solutions

The [finer-grid follow-up](BRESSLOFF_ARC_REFINEMENT.md) recovered the
99-site states by changing the sampling position of the predictors.
The [turn on 99 sites](BRESSLOFF_ARC_TURN99.md) connects a different pair.

**The failed step from 10% to 9.875% aimed below a local minimum in gain.**
On 81 × 81 sites the curve from the second solution turns near **9.9533%**
above onset. Following it back to 10% gives a third solution. On 85 × 85
sites the turn shifts to about **9.9279%**. The first solution, reached by
increasing gain from 6%, remains separate over the part of the curve traced
here. A connection elsewhere is still possible.

These results concern our finite, biased, single-cell version of the
orientation model in [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The turn and the three values below are numerical findings from this study.
They do not establish which patterns appear spontaneously or identify an
exact parameter set for the published figure.

## What happens at exactly 10% above onset?

X measures the first wave along its critical angular profile. Y averages
the other two projections. The [original comparison](BRESSLOFF_ENDPOINT.md)
found two positive small-X solutions by taking different routes. The
calculation here starts at the second one.

| Spatial sites | First, from 6% | Second, fixed-gain restart | Third, after the turn |
|---|---:|---:|---:|
| 81 × 81 | 0.012935 | 0.020208 | 0.021227 |
| 85 × 85 | 0.013305 | 0.019381 | 0.020174 |
| 99 × 99 | 0.014416 | Unresolved | Unresolved |

The entries are X/Y. Each converged field at this gain has maximum equation
residual below 5 × 10⁻¹³. On 85 sites the third ratio is close to the
second ratio on 81 sites. Comparing only the ratios across grids could
therefore misidentify which solution the curve reaches.

| Grid | Comparison | Relative field distance | Lower bound after any translation | Relative change of whole first wave |
|---|---|---:|---:|---:|
| 81 | First vs second | 0.919% | 0.882% | 35.50% |
| 81 | Third vs second | 0.174% | 0.171% | 5.36% |
| 81 | Third vs first | 1.054% | 1.007% | 62.12% |
| 85 | First vs second | 0.775% | 0.746% | 30.89% |
| 85 | Third vs second | 0.182% | 0.177% | 4.81% |
| 85 | Third vs first | 0.888% | 0.850% | 50.19% |

Distances use the second named field in each row as denominator. The whole
first wave includes every orientation of the (1, 0) Fourier coefficient.
Taking magnitudes of all spatial Fourier coefficients in every angular
channel gives a translation-invariant lower bound by the reverse triangle
inequality. A translation cannot account for any of the three differences.
Values in the table are rounded.

## How we followed the curve

We solve the same stationary equation on one periodic cell with 120°
reciprocal basis, 48 orientations, finite angular kernel and logistic
bias 0.01. The excess gain is e = μ/μc − 1. The field has joint spatial
inversion symmetry. We do not force the last two wave amplitudes to agree.
The [solver](../tools/bressloff_arc.py) uses the entire field, including
higher harmonics, in the predictor and corrector.

1. Reconstruct the two original 81-site solutions from the archived
   anchors. Check the projections, wave norms and field separation against
   the [path report](../reports/bressloff-paths.json).
2. Write the state as w = (u/√N, e), with N the number of field entries.
   The squared distance is the mean squared field change plus the squared
   gain change. Solve the differentiated field equation for a unit tangent
   t, initially toward decreasing gain, then oriented by the previous tangent.
3. Predict w + h t. Correct the field and the gain simultaneously with
   Newton iteration, using a matrix-free GMRES solve. The additional
   equation fixes the projection onto t at h. Gain can reverse direction
   without making that equation singular. Recompute the tangent at every
   corrected sample.
4. On 81 sites, reduce h from 0.0008 to 0.0002, 0.00005 and 0.0000125
   near the turn. Bisect the chord twice with perpendicular correction
   planes. Follow the increasing side past 10%, interpolate across 10%
   and correct the original equation at exactly that gain.
5. On 85 sites, interpolate and correct each of the three 10% fields
   independently. Follow the second through the turn and the third
   backward. At 9.936% correct both predictions at fixed gain. Their
   relative field distance is 1.24 × 10⁻¹³. The report orders the samples
   from the second toward the third, reversing the backward tangents.
   The two overlapping ends are recorded separately under `join`.

## How well is the turn resolved?

| Grid | Smallest sampled excess | de/ds before | de/ds after | Least adjacent tangent dot product |
|---|---:|---:|---:|---:|
| 81 | 9.953297% | −0.00389 | +0.01337 | 0.885 |
| 85 | 9.927858% | −0.08858 | +0.01297 | 0.898 |

The signs refer to consecutive oriented tangents on either side of the
minimum. The listed gains are sample minima. They give a numerical location
for each turn without claiming an exact critical point. The largest
absolute equation residual over the 35 samples is below 6.3 × 10⁻¹⁴.
The norm of the differentiated equation error is below 2.0 × 10⁻¹⁰.

A single step of 0.00005 near each turn gave a large change in tangent.
We therefore approached the same plane again using shorter steps. On 81
sites the repeat crossed the minimum. On 85 sites it checked the steep
approach just before the minimum. The relative field discrepancies were
1.47 × 10⁻¹³ and 3.26 × 10⁻¹³. The plotted paths include the intermediate
samples. Longer exploratory steps failed the Newton or GMRES limits and
were excluded. Halving the earlier fixed-gain step to 9.9375% also failed
within 12 Newton iterations on 81 sites.

## What remains open

Both turn locations exceed 9.875%. This explains why a reverse step of
that size cannot stay on this local segment. It does not rule out other
solutions at 9.875%. We have neither a global branch diagram nor a
stability calculation for these three solutions.

The [independent spatial study](BRESSLOFF_ARC_GRID.md) covers the original
two fields. For the third, the 81-to-85 change is 0.206% in the field,
5.17% in the first wave and 5.22% in X. Each exceeds the earlier working
tolerance. The 85-to-99 transfer of the third solution reached the
12-iteration Newton limit, as did the direct and staged transfers of the
second. Only the first field converged on 99 sites in these tests. The
number of solutions and the location of any turn in the continuum remain
unknown. Smaller increments in spatial resolution between 85 and 99 would
test where the current paths become difficult to follow.

## Reproduce locally

Use NumPy and SciPy. Matplotlib is needed only for the plot. Run from
the repository root. Reconstructing the fields is CPU intensive.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_arc.py --out "$env:TEMP/bressloff-arc.json"
Get-FileHash "$env:TEMP/bressloff-arc.json", reports/bressloff-arc.json
python -m unittest discover -s tools -p 'test_bressloff_arc*.py'
python tools/bressloff_arc_plot.py --out "$env:TEMP/figure38"
```

The plotting command uses the archived [arc](../reports/bressloff-arc.json)
and [grid](../reports/bressloff-arc-grid.json) reports and exports a PNG and
a CSV. The CSV uses fractional excess gain. Tests include a parabola with
a known turn, agreement with a fixed-gain solve on a regular segment and
checks of the archived evidence. Compare residuals and observables as well
as hashes across numerical libraries.
