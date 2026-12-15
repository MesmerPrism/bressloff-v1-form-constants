# Figure 38 · The spatial grid changes which solution the solver finds

**We recovered three distinct stationary fields on every odd grid from 85 to
99 sites per side.** At 99 sites all three differ from the previously
known direct solution, even allowing spatial translations. A separate
[reflection check](BRESSLOFF_ARC_MIRROR.md) found a fifth field.
The [stability tests](BRESSLOFF_ARC_STABILITY.md) found a growing
disturbance for all five. These are solutions of sampled equations.
The number of solutions and their stability in the continuum remain open.

The [earlier calculations](BRESSLOFF_ARC_GRID.md) reached the Newton limit
when transferring the second state to 99 sites. The third state also
failed to transfer from 85 to 99. These failures turned out to depend on
how we initialized Newton's method. Taking smaller steps by itself did
not preserve the three paths.

## Three paths at the same gain

The labels refer to the three [85-site starting fields](BRESSLOFF_ARC.md).
The first came from increasing the gain from 6% above onset. The second
came from a fixed-gain restart. The third came from following the second
around a turn in gain. We keep those labels when the ratios change order.

| Grid | Predictor | First X/Y | Restart X/Y | Return X/Y | Return vs restart, field | Lower bound after any shift |
|---:|---|---:|---:|---:|---:|---:|
| 85 | Anchor | 0.013305 | 0.019381 | 0.020174 | 0.1825% | 0.1767% |
| 87 | Shift from 85 | 0.013485 | 0.019001 | 0.019668 | 0.1848% | 0.1780% |
| 89 | From 85 | 0.013666 | 0.018652 | 0.019183 | 0.1820% | 0.1746% |
| 91 | Shift from 89 | 0.013845 | 0.018311 | 0.018711 | 0.1802% | 0.1723% |
| 93 | From 89 | 0.014028 | 0.017992 | 0.018261 | 0.1740% | 0.1661% |
| 95 | Shift from 93 | 0.014214 | 0.017675 | 0.017819 | 0.1679% | 0.1601% |
| 97 | From 93 | 0.014409 | 0.017371 | 0.017400 | 0.1569% | 0.1500% |
| 99 | Shift from 97 | 0.014619 | 0.017056 | 0.016983 | 0.1443% | 0.1385% |

X and Y are the critical projections of the first wave and the mean of
the other two. For shifted fields we report Y after aligning the phase.
The native signed value is recorded separately. The distances use the
full fields relative to the restart. The lower bound uses every spatial
Fourier magnitude at every orientation. It follows from the reverse
triangle inequality and translation invariance of the magnitudes.

Notice the reversal in the last two ratios. At 97 the two ratios differ
by just 0.17% of the restart value, yet the fields differ and have
different growth rates. On 99 sites the return ratio is smaller.
A crossing in this projection cannot establish a branch intersection.

## What went wrong with smaller steps?

1. **Two-site increments without a shift.** On 87 sites the restart
   failed and the other two starts converged to the same field within
   2.2 × 10⁻¹⁴. From there both paths went to the 89-site restart
   solution within 1.6 × 10⁻¹³, then failed at 91. The report retains
   each failure. Later unattempted steps are null.
2. **Four-site increments without a shift.** Direct transfers from 85
   to 89, then 93 and 97, kept three distinct solutions. The whole-field
   changes from 93 to 97 range from 0.137% to 0.162%. The first-wave
   changes range from 2.58% to 4.87%. They exceed our earlier working
   tolerances of 0.1% and 1% respectively.
3. **Intermediate grids with a shift.** At each four-site step we also
   took the source field to the next odd grid, two sites finer. We
   shifted its interpolant by half a period on the second lattice axis
   before solving. This gave three distinct solutions on all four
   intermediate grids, including 99.
4. **Independent checks at 99.** Repeating from the already shifted
   95-site fields without a further shift gave the same three 99-site
   fields within 1.3 × 10⁻¹³. Without the shift from 97, the restart
   failed. Both other starts reproduced the original direct 99-site
   solution within 3.5 × 10⁻¹⁴. Its ratio is 0.014416. The three shifted
   results have translation lower bounds of 0.277%, 0.399% and 0.414%
   relative to this fourth field.

## Why starting position matters

The orientation model follows [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769)
with the same finite angular kernel, logistic bias 0.01, 48 orientations,
one 120° periodic cell and 10% excess gain as in the previous test.
A half-period shift multiplies mode (i, j) by (−1)ʲ. It preserves the
inversion center of an even periodic field and changes the signs of the
last two critical projections together. On an odd grid this shift is
halfway between integer sample positions. It is not a permutation of
the sampled values.

The nonlinear response is evaluated at the grid sites. A fractional
shift and this sampled operation need not commute. For example, at 99
sites the corrected shifted fields all satisfy the native equations
within 5 × 10⁻¹³. Undoing the shift **without a new solve** leaves maximum
residuals from 0.00348 to 0.00359. We undo it only for comparison.
The stability calculations use the native solved fields.

The choice of starting position came from looking at the earlier
failures. The agreement from 95 and 97 is a numerical cross-check of
the 99-site solutions. It does not show convergence of the fields as
the sampling interval tends to zero, or that the same pair remains
connected at every intermediate grid.

## Reproduce

The [report](../reports/bressloff-arc-refinement.json) contains the
native residuals and aligned comparisons. The [generator](../tools/bressloff_arc_refinement.py)
can rebuild the three starts using the earlier continuation. Alternatively,
extract Figure38-refinement.zip and pass that directory as `--states`
to reuse its six fields at 81 and 85. The solver checks the anchors.
Use a separate output directory for regenerated fields.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_arc_refinement.py --out "$env:TEMP/bressloff-arc-refinement.json" --save "$env:TEMP/figure38-fields"
python -m unittest discover -s tools -p 'test_bressloff_arc*.py'
python tools/bressloff_refinement_plot.py --out "$env:TEMP/figure38"
```

The plot and CSV use the archived refinement, mirror and stability reports.
Blank rates in the CSV indicate fields without a stability test. The
plot connects comparable ratios across grids for readability. Each point
was corrected independently on its own grid.
