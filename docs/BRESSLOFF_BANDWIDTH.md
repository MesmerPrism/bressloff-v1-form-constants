# Figure 38 · Separating spatial and angular resolution

**The largest remaining differences in this test came from the number
of spatial modes retained.** At 10% above onset the first two spatial
steps beyond 117 modes brought the full field within the original 0.1%
tolerance. Taking the two steps together gave a larger difference.
At the final cutoff of 171 modes both the comparison with 153 and
the wider comparison with 135 passed all three criteria. The changes
shrank over this sequence. The amplitude ratio still oscillates, so
these tests leave the continuum limit open.

This test follows the corrected restart from the [response sampling
study](BRESSLOFF_OVERSAMPLE.md). The starting point is our implementation
of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769) on
one periodic cell with 120° reciprocal basis, the even orientation branch,
finite angular kernel and bias 0.01. Every field uses the same spatial
phase. The extra resolution tests are our numerical diagnostics.

## Three different numerical choices

- **N** is the number of retained Fourier modes on each spatial axis.
  Increasing N permits shorter wavelengths on the same cell.
- **P** counts the samples per spatial axis used to evaluate the nonlinear
  response. We use P = 3N unless indicated. The result is projected back
  onto the retained modes.
- **M** is the number of evenly spaced orientations over half a turn.
  The numerical integral over the lateral connection aperture has a
  separate order. We checked that integral too.

We retained the [endpoint criteria](BRESSLOFF_ENDPOINT.md). We interpolate
the coarser field to the finer grid, including the orientation axis when
needed. We divide the norm of the difference by the norm of the finer
field. The full-field limit is **0.1%**. The complex (1, 0) coefficient
across all orientations and its projection X each have a **1%** limit.
All three must pass. These are pairwise tolerances. They give no bound
on the distance to a continuum solution.

## Spatial steps with 48 orientations

For each new N we solved the stationary equation again, starting from
the previous solution. The ratio uses X divided by the magnitude of the
mean of the other two wave projections. All changes below are percentages.

| N | P | Ratio | Full field | Whole wave | X |
|---:|---:|---:|---:|---:|---:|
| 99 | 297 | 0.01723232 | — | — | — |
| 117 | 351 | 0.01736823 | 0.10615% | 0.76932% | 0.78249% |
| 135 | 405 | 0.01729289 | 0.07902% | 0.42809% | 0.43554% |
| 153 | 459 | 0.01733386 | 0.05658% | 0.23229% | 0.23632% |
| 171 | 513 | 0.01731208 | 0.04434% | 0.12361% | 0.12577% |

Since the ratio alternates, we compared fields 36 modes apart as well.
These comparisons use the existing solutions at both endpoints.

| N per side | Full field | Whole wave | X |
|---|---:|---:|---:|
| 99 to 135 | 0.15080% | 0.34447% | 0.35037% |
| 117 to 153 | 0.11163% | 0.19483% | 0.19819% |
| 135 to 171 | 0.08309% | 0.10896% | 0.11084% |

Holding N = 135 and increasing P from 405 to 540 changed the corrected
field by 5.18 × 10⁻¹³ in relative norm. At N = 171 the field solved at
P = 513 had a maximum absolute residual of 1.52 × 10⁻¹³ when re-evaluated at
P = 684. The latter is a residual check on a frozen field. Across the
ten new solves the largest residual from independent separable
resampling and the native kernel was below 7.1 × 10⁻¹⁴.

## Changing orientation count separately

We fixed the spatial and response grids within each pair. The original
operator re-estimates the critical wavelength at each M. The critical
wavenumber varied by less than 8 × 10⁻⁸ and the gain by less than
10⁻¹⁵. In a separate control we fixed both at their 48-orientation
values and increased the Gauss–Legendre order for the lateral aperture
from 96 to 768. This keeps physical scale fixed and reduces numerical
error in integrating the narrow angular response of high spatial modes.

| N | P | M | Original operator, field change | Fixed scale and finer aperture integral |
|---:|---:|---|---:|---:|
| 99 | 297 | 48 to 72 | 0.000634% | 0.000259% |
| 99 | 297 | 72 to 96 | 0.000586% | 0.000077% |
| 99 | 297 | 48 to 96 | — | 0.000259% |
| 135 | 405 | 48 to 72 | 0.000790% | — |

All these comparisons passed all three limits. The fixed-scale control
changes two settings together, so its difference from the original
operator cannot be assigned solely to wavelength. At 48 orientations
the wavelength is already identical, and increasing just the quadrature
order changed the field by 0.000566%. Re-evaluating the three controlled
fields with 1,024 quadrature nodes gave maximum residuals below
1.3 × 10⁻¹⁴. The finer aperture check covers N = 99 only.

## One cell and larger domains

The [one-cell stability comparison](BRESSLOFF_BANDWIDTH_STABILITY.md)
finds that the two leading modes shift the pattern. Their rates are too
small to sign. The next disturbance decays 0.93% more slowly at 135 than
at 117 modes. The 0.1% field tolerance concerns stationary solutions.
It says nothing about uncertainty in a growth rate.

We limited the spectrum calculation to 135 modes and 48 orientations.
The 405 × 405 × 48 response grid has 7,873,200 entries. The matrix-free
eigensolves took about six minutes on one CPU thread and used about
2.5 GiB at peak. We stopped the field series at 171 modes. The spectrum
at finer cutoffs and other angle counts remains untested. None of these
runs enlarge the periodic cell or admit disturbances with longer
periods. The [larger-domain calculations](BRESSLOFF_MULTICELL.md) address
a different test. They would need to be repeated for this corrected
branch before drawing conclusions about its behavior on a larger sheet.

## Reproduce the calculation

The [resolution report](../reports/bressloff-bandwidth.json) stores
measurements of the two previous fields, nine new solves and the final 171-mode
extension. The [stability report](../reports/bressloff-bandwidth-stability.json)
retains the earlier 117-mode row. The plot includes the [85-to-99
comparison](../reports/bressloff-oversample.json) for context.

Use Python 3.12 with NumPy and SciPy. Matplotlib is optional for the plot.
Extract Figure38-bandwidth-fields.zip into `fields/` beside `tools/`.
Only restart-297.npy and cutoff-117.npy are needed for the first command
that solves the field. Omit its `--states fields` to rebuild from the
earlier branch calculations. To repeat stability alone, use
`--states fields` for the stability script. The plot reads the archived
reports. Keep new results in a separate directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_bandwidth.py --states fields --save replay/fields --out replay/bandwidth.json
python tools/bressloff_bandwidth_stability.py --states replay/fields --out replay/stability.json
python tools/bressloff_bandwidth_plot.py --out replay
python -m unittest discover -s tools -p "test_bressloff_bandwidth*.py"
```
