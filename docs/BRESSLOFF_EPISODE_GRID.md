# Sensitivity of square-like episodes to grid size and period

The same 24 of 96 field and seed pairs passed through a square-like state
in all four conditions. Six came from the scalar field, 11 from the odd
field and seven from the even field. All 384 trajectories ended as rolls.
Refining the spatial grid preserved every sampled entry and exit time.
Changing the cell period shifted the times, sometimes substantially.

| Grid and period | Runs with an episode | Median span | Largest absolute span change | Linear growth times by time 1,800 |
|---|---:|---:|---:|---:|
| 9 × 9, critical | 24/96 | 160 | — | 21.60 |
| 13 × 13, critical | 24/96 | 160 | 0 | 21.60 |
| 9 × 9, 5% shorter | 24/96 | 180 | 140 | 21.09–21.19 |
| 9 × 9, 5% longer | 24/96 | 170 | 110 | 21.13–21.23 |

Both period changes slowed linear growth. Every first qualifying sample
arrived 10 or 20 model time units later. Spans changed in both directions.
In the odd field, shortening the period reduced seed 66's span from 420
to 290 and raised seed 67's from 340 to 480. Lengthening it raised seed
66's span to 530. The median paired change was zero in each comparison,
even though the medians across runs differed.

The count depends on accepting one qualifying sample. Odd seed 70 met the
criterion at times 770 and 780 in the primary run and only at 790 with
the shorter period. Requiring two consecutive samples would give 23/96
for the shorter period and 24/96 for the other three conditions.

## What stays fixed

The [transient experiment](BRESSLOFF_TRANSIENTS.md) starts 32 trajectories
in each of the scalar, odd and even fields. We rerun those 96 primary
trajectories and pair each one with three variants by field and seed.
All runs use the same centered tanh response, wrapped kernel, one periodic
square cell and 24 orientations in the angular fields. The gain for each
field stays at 1.012 times its original critical gain. Midpoint integration
uses a step of one through time 1,800.

The primary grid samples one critical wavelength at nine points per side.
The finer grid samples the same period at 13 points per side. We Fourier
interpolate each original 9 × 9 Gaussian noise field (standard deviation
0.0001), so the additional spatial frequencies start empty. In the two
period tests we keep the 9 × 9 samples and change the physical side length
by ±5%. This keeps the initial pattern fixed in fractional cell coordinates.
Period and physical sample spacing change together. We do not test their
interaction with refinement.

## Reading the measurements

Every ten time units we require spatial RMS of at least 0.05, a combined
power share of at least 80% in the two perpendicular fundamental modes
and their conjugates, and a weaker amplitude at least 80% of the stronger.
An isolated qualifying observation counts, with a span of zero. For each
qualifying run we use the longest span from first to last consecutive
qualifying sample. Entry and exit times between samples remain unknown.
The final family label uses the original, lower RMS floor of 0.001.

The [report](../reports/bressloff-episode-grid.json) records every window
and endpoint. Each summary counts runs meeting the criterion in both
conditions, in the primary alone (`lost`) and in the variant alone
(`gained`). Span differences use variant minus primary for pairs with
episodes in both. The pooled medians use the individual runs across
fields. The study reuses the same seeds throughout, so its counts cannot
estimate incidence in people or establish long-term stability.

For period factor *p*, the fundamental wavenumber is the critical
wavenumber divided by *p*.
The reported `linear_rate` is μ times the leading eigenvalue of the
connectivity at this wavenumber minus one. For rate *r* and a unit step,
the linearized midpoint multiplier is 1 + *r* + *r*² / 2. The report's
`growth_times` multiplies its natural logarithm by 1,800. This clock
describes small perturbations in a fundamental mode. It does not predict
the duration of nonlinear competition.

## Reproduce

Use the [numerical dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions)
and run from the repository root.

```powershell
python tools/bressloff_episode_grid.py --out "$env:TEMP/bressloff-episode-grid.json"
Get-FileHash "$env:TEMP/bressloff-episode-grid.json", "reports/bressloff-episode-grid.json"
python -m unittest discover -s tools -p test_bressloff_episode_grid.py
```
