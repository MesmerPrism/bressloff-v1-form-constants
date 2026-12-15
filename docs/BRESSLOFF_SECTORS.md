# Figure 38 · Stability on larger periodic domains

The [follow-up](BRESSLOFF_LONGWAVE.md) completes the 8 × 8 comparison,
adds seven directions at each longer period and tests the slowest
predicted long-wave direction. This page records the original 64 tests.

**All 64 leading growth rates were negative.** The corrected Figure 38
pattern resisted the tested longer-period disturbances in the linear
calculation. At 135 spatial modes per side, the slowest tested disturbance
took about 374 model time units to halve on a two-cell repetition.
At 128 cells that estimate rose to 871,336. A nearly unchanged pattern
over a short run can therefore hide very slow decay.

We tested the corrected restart at 10% above onset from the
[oversampling study](BRESSLOFF_OVERSAMPLE.md) and its
[finer counterparts](BRESSLOFF_BANDWIDTH.md). This is one periodic
solution of our implementation of [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The even orientation branch, 120° reciprocal basis, 48 orientations,
finite angular kernel, bias 0.01 and 96-point angular aperture integral
were fixed. The nonlinear response uses three times the spatial mode
count per side. These are generated numerical diagnostics.

## What was covered

Let D be the number of copies of the original cell along each lattice
coordinate. Moving by one cell advances the phase of a disturbance by
i/D and j/D turns along the respective axes. Each pair (i, j) gives a
sector of the linearized equation. Complex conjugates have equal
growth rates, so one calculation covers a pair of opposite shifts.
The zero shift is the [one-cell problem](BRESSLOFF_OVERSAMPLE_STABILITY.md).
Its two nearly neutral translations remain outside this comparison.

| D | Nonzero sectors tested up to conjugacy | 99 modes | 135 modes | 171 modes |
|---:|---|---:|---:|---:|
| 2 | All 3 | −0.00186395 | −0.00185353 | −0.00184690 |
| 3 | All 4 | −0.00125071 | −0.00124245 | — |
| 4 | All 9 | −0.00076462 | −0.00075930 | — |
| 8 | 5 selected | −0.00020234 | −0.00020087 | — |
| 32 | 5 selected | −0.00001281 | −0.00001272 | — |
| 128 | 5 selected | −8.0141 × 10⁻⁷ | −7.9550 × 10⁻⁷ | −7.9198 × 10⁻⁷ |

Each entry is the **largest growth rate among the tested sectors** per
model time unit. A dash means the case was omitted. The D = 4 calculation
reuses three half-period shifts from D = 2. That leaves 13 distinct
short-period solves at each of the first two resolutions. Fifteen longer
waves at each resolution and eight repeats at 171 modes bring the total
to 64. The half-life of a linear mode is log(2) divided by the magnitude
of its negative rate. This is a linear prediction in model units.

## Direction and resolution

The five selected shifts are (1, 0), (0, 1), (1, 1), (2, 1) and (1, −1)
divided by D. The last two include directions that showed growth for
[different unequal patterns](BRESSLOFF_FIRST.md). The present solution
has a much smaller first-wave ratio, about 0.0173. Its outcome cannot
be substituted for those earlier measurements.

| Pair at D = 128 | 99 modes | 135 modes | 171 modes |
|---|---:|---:|---:|
| (1, 0) | 0.8014 | 0.7955 | 0.7920 |
| (0, 1) | 1.1886 | 1.1776 | 1.1711 |
| (1, 1) | 1.1812 | 1.1723 | 1.1670 |
| (2, 1) | 1.2158 | 1.2069 | 1.2017 |
| (1, −1) | 1.2239 | 1.2127 | 1.2062 |

This table gives **decay magnitudes in millionths per model time unit**.
The (1, 0) shift decays slowest in each comparison. With the 120°
reciprocal basis the first three pairs have equal wavevector length.
At the same D the last two are √3 times longer in reciprocal space,
so comparing all five mixes wavelength and direction.

The slowest sampled rate magnitude fell about 1.18% between 99 and
171 modes at D = 128. At 135 modes the same direction took about
54,499 model time units to halve at D = 32. Increasing D fourfold gave
almost sixteen times the half-life. This is consistent with decay
proportional to squared wavenumber in this direction over that interval.

## Independent checks

The [solver](../tools/bressloff_sectors.py) works with the Fourier
coefficients of the physical perturbation. For a shift s, retain the
integer indices k satisfying |k + s| ≤ N/2 along each axis. A half
step therefore includes both endpoints. The slope of the response
is evaluated on the dense grid. Its Fourier coefficients are real
because the field is centered under spatial inversion. Multiplication
by the slope in physical space becomes convolution over all differences
of retained indices. We use a zero-padded real FFT for this convolution.
It gives the projected action without materializing D² copies of the field.

We apply the shifted kernel after the slope. The product is generally
nonsymmetric but has real spectrum because the projected slope is
positive definite and the kernel symmetric. We solve for the eigenvalue
with largest real part and subtract the unit leak. The original
[two-cell solver](BRESSLOFF_DOUBLE.md) used the symmetric formulation.
Its 99-mode rate for (½, 0) agrees within 2 × 10⁻¹⁵.

The [independent probe](../tools/bressloff_sector_probe.py) reconstructs
real disturbances at three phases separated by π/3. It uses centered
nonlinear differences with amplitude bounds 0.0002 and 0.0001 and
cancels the leading step error by Richardson extrapolation. Phase
projection recovers the complex envelope. A separate angular quadrature
implementation applies the shifted lateral kernel. A small-grid test
also checks the result against an explicit three-by-three tiling.

Across all 64 cases the largest eigenpair residual was 1.801 × 10⁻¹¹.
The largest normalized nonlinear difference residual was below 1.803 × 10⁻¹¹.
The largest absolute difference between the two rate estimates was
8.1 × 10⁻¹⁵. We flag a sign as unresolved when the magnitude of the
rate is at most ten times the larger residual. All 64 signs cleared
that check. These errors assess the discrete equations only.

## Limits

For D = 8, 32 and 128 the five shifts are a sample. Growth at another
shift or repetition count remains possible. Changing angular resolution
in the spectral calculation, longer nonlinear evolution and continuum
stability remain open. The 0.1% tolerance in the field study concerns
stationary field differences. It does not bound errors in growth rates.

## Reproduce

Extract Figure38-bandwidth-fields.zip into `fields/` beside `tools/`.
The required arrays are restart-297.npy, n135-m48-p405.npy and
n171-m48-p513.npy. The [resolution study](BRESSLOFF_BANDWIDTH.md)
and [oversampling calculation](BRESSLOFF_OVERSAMPLE.md) explain how
to rebuild them. Use a fresh work directory for a full computation.
An existing one reuses eigenvectors and reruns the nonlinear checks.
NumPy and SciPy are required. The chart also uses Matplotlib.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_sectors.py --states fields --work replay/sectors --out replay/sectors.json
python tools/bressloff_sector_plot.py --out replay
python -m unittest discover -s tools -p "test_bressloff_sector*.py"
```

For parallel runs, omit `--out` and run disjoint jobs with
`--group short` or `--group long`, each with `--n 99` and `--n 135`,
plus one `--group fine --n 171` job. They can share a work directory.
Use `--group assemble --work replay/sectors --out replay/sectors.json`
after all five jobs finish. The plot and CSV read the
[archived report](../reports/bressloff-sectors.json). Compare rates,
signs and residuals across numerical libraries.
