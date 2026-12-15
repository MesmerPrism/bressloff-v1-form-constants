# Figure 38 · How the response grid changes the answer

**Follow-up in 1.6.5.** The [resolution study](BRESSLOFF_BANDWIDTH.md)
tests larger spatial cutoffs and independently varies orientation count.

**All five starts led to the same pattern when we doubled the response
samples per side.** The five fields were accurate solutions of the original
99 × 99 equations. That grid also determined where the model evaluated its
nonlinear response. Sampling that response more finely changes both the
number of solutions we recover from these starts and the
[measured growth of disturbances](BRESSLOFF_OVERSAMPLE_STABILITY.md).

This is a numerical test of our implementation of
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
It addresses one Figure 38 calculation. The results leave open the
existence of other branches and the behavior of larger domains.

## What we held fixed

We used the even orientation branch on one 120° periodic cell, 48
orientation samples, the finite angular kernel and bias 0.01. At 10%
above onset the gain is 1.10 times the critical gain. The primary test
retains 99 Fourier modes on each spatial axis, from −49 to 49. Only
the number of spatial samples per side used for the response, p, varies.

A nonlinear function of a field can contain frequencies above the highest
one in that field. On the original grid, those frequencies can appear at
lower frequencies. This aliasing can make the answer depend on the position
of the pattern relative to the grid. We zero-pad the field's Fourier
coefficients, evaluate the response on p × p sites, keep only the original
modes and apply the same kernel. The Jacobian uses the response slope on
the same dense grid. We solve for the stationary field by Newton iteration
with GMRES, preserving spatial inversion about the chosen center.

## First test the original fields without moving them

For each of the five [original solutions](BRESSLOFF_ARC_STABILITY.md)
we evaluated the stationary equation F at the same field u. Separately we
shifted the field by π/√3 radians on the second lattice axis using Fourier
phases. We measured the largest absolute component of F(Tu) − T F(u),
where T is that translation. An exact translation symmetry gives zero.
A half-period shift alone would give a misleadingly good result for
every even p because it moves by an integer number of samples.

| p | Largest translation error across five fields | Range of maximum residuals on the original fields |
|---:|---:|---:|
| 99 | 3.52 × 10⁻³ | 5.12 × 10⁻¹⁵ to 2.16 × 10⁻¹⁴ |
| 150 | 1.19 × 10⁻⁴ | 0.003589 to 0.003674 |
| 198 | 8.85 × 10⁻⁷ | 0.003534 to 0.003609 |
| 297 | 2.30 × 10⁻¹⁰ | 0.003533 to 0.003608 |
| 396 | 6.35 × 10⁻¹⁴ | 0.003533 to 0.003608 |

The translation error falls by more than ten orders of magnitude. The
original fields still miss the better sampled equation by about 0.0036.
Conversely the corrected p = 396 field has a residual of about 0.00174
when put back into the original equation. Both effects matter when
interpreting the earlier grid refinement.

## Correct each start at the same gain

X is the first wave projection. We use the magnitude of the mean of the
other two projections as the denominator, since shifting by half a period
reverses both signs. The table compares the full orientation fields in
relative L² norm. We translated the direct solution by its known half
period for comparison only. Every residual uses the unshifted native field.

| Initial field | Original ratio | Ratio at p = 198 | Relative difference from corrected restart |
|---|---:|---:|---:|
| Lower | 0.01461851 | 0.01723224 | 9.04 × 10⁻¹³ |
| Restart | 0.01705604 | 0.01723224 | 0 |
| Returned | 0.01698300 | 0.01723224 | 9.30 × 10⁻¹³ |
| Corrected reflection | 0.01691174 | 0.01723224 | 8.73 × 10⁻¹³ |
| Direct | 0.01441585 | 0.01723224 | 3.52 × 10⁻¹³ |

We refined the corrected restart alone. From 198 to 297 samples per side
the field changed by 1.22 × 10⁻⁷. From 297 to 396 it changed by
2.21 × 10⁻¹². The final ratio is 0.01723232062. We also checked all 14
corrected fields by resampling each spatial axis independently with
SciPy and applying the original kernel in the native representation.
The largest residual in that check was below 6 × 10⁻¹⁴.

## What happened near the earlier turn

The [99-site continuation](BRESSLOFF_ARC_TURN99.md) turned near 9.92388%
above onset. At 9.92395509437103% the original two comparison fields
differed by 0.0942%. At exactly that gain and p = 198 we corrected each
of them separately. Both agree to within 3.3 × 10⁻¹³ in relative field norm
with a third solve starting at the corrected 10% restart.

| Decreasing excess gain | Corrected ratio at p = 198 |
|---:|---:|
| 10% | 0.017232245 |
| 9.92395509437103% | 0.017210385 |
| 9.900% | 0.017203416 |
| 9.875% | 0.017196101 |

These solves reach below the old minimum, including the gain where the
earlier reverse step failed. They give no evidence for the same split
under oversampling. Fixed-gain steps can skip a turn or change branches.
They cannot establish uniqueness or exclude a nearby fold.

## Increasing the number of retained modes is a separate test

We interpolated the 99-mode, p = 297 solution to two other cutoffs,
corrected at 10% with p set to three times each cutoff, then compared
adjacent solutions on the finer grid.

| Modes per side | p | Ratio | Relative field change | First-wave change |
|---:|---:|---:|---:|---:|
| 85 | 255 | 0.01746593 | — | — |
| 99 | 297 | 0.01723232 | 0.1361% | 1.3322% |
| 117 | 351 | 0.01736823 | 0.1062% | 0.7693% |

The ratio changes direction and both field differences exceed the
[earlier 0.1% tolerance](BRESSLOFF_ENDPOINT.md). The first-wave measure
compares its full complex coefficient across orientations. The
[leading non-translation mode](BRESSLOFF_OVERSAMPLE_STABILITY.md) still
decays at 117. More spatial modes and independent angular refinement
are needed for a continuum claim. Growth on larger domains is a separate
question.

## Reproduction

The [report](../reports/bressloff-oversample.json) stores residuals,
iteration histories, projections and field comparisons. The companion
[stability report](../reports/bressloff-oversample-stability.json) uses the
corrected fields. We used Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0 and
Matplotlib 3.10.8 for the optional plot. Run from the source package root.
Use the optional Figure38-oversampling-fields.zip extracted into
`fields/` to skip rebuilding the original solutions. Each input is checked
against the earlier measurements. Write fresh results to a separate folder.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_oversample.py --states fields --save replay/fields --out replay/oversample.json
python tools/bressloff_oversample_stability.py --states replay/fields --out replay/stability.json
python tools/bressloff_oversample_plot.py --out replay
python -m unittest discover -s tools -p "test_bressloff_oversample*.py"
```

Omit `--states fields` on the first command for the longer rebuild from
the branch calculations. To repeat only the stability analysis, supply
`--states fields` to the second command. The plot and CSV use the archived
reports for a fixed comparison. Rates close to zero and the last digits
of residuals can vary with the numerical libraries. Compare fields and
residuals before interpreting such changes.
