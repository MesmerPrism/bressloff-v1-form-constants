# How long do square-like fields last on one cell?

At 1.2% above onset, 24 of 96 trajectories passed through a square-like
pattern. All 96 ended as rolls. At double the excess gain, 24 again met the
square criteria, and none did so at the endpoint. Of those 96 runs, 93 ended
as rolls. In the even field, seed 70 ended with unequal waves and seeds 58
and 76 had less than 80% of spatial power in the two expected modes.
All 96 below-onset controls stayed outside the square criterion at every sample.

| Field | Seeds ever square at +1.2% | Median span | Seeds ever square at +2.4% | Median span |
|---|---:|---:|---:|---:|
| Scalar | 6/32 | 155 | 6/32 | 90 |
| Odd | 11/32 | 160 | 11/32 | 100 |
| Even | 7/32 | 200 | 7/32 | 120 |

For example, the odd field at seed 66 met the criteria from time 810 through
1,230 at +1.2%. Its weaker amplitude fell from 98.5% of the stronger one to
80.7% across this interval. At time 1,800 that ratio was 2.4%, even as the RMS
rose from 0.052 to 0.128. The pattern lost one direction as the field grew.

A stricter balance requirement of 90% reduces the primary counts to 2, 6 and
5. Lowering the RMS floor to 0.001 while keeping 80% balance raises the counts
to 7, 12 and 8. The counts depend on how much small-signal growth we include.

## What counts as a square

The [noise experiment](BRESSLOFF_REPRODUCTION.md#what-grows-from-noise) classifies
the field at the end of each run. Here we also sample every ten model time units.
We use the same spectral solver, a 9 × 9 periodic square with one critical
wavelength per side, 24 orientations for the angular fields, wrapped kernels,
a centered tanh response and midpoint steps of one. Each run starts from
independent Gaussian samples of standard deviation 0.0001. We reuse seeds 11,
23, 37, 53 and 54 through 81 across gain settings. No square or roll is inserted.

At each observation we project onto the leading eigenvector for each of the
two perpendicular fundamental waves. A square-like observation requires all
three conditions.

* Spatial RMS after removing the spatial mean in each orientation reaches 0.05.
* The two projections and their conjugates capture at least 80% of nonuniform power.
* The smaller projected amplitude reaches 80% of the larger one.

The amplitude floor excludes most of the initial small-signal growth. We retain
the original RMS floor of 0.001 for the final family label. Both floors and the
balance test are descriptive choices. We vary each cutoff separately in the
[report](../reports/bressloff-transients.json) with `ever_rms_001` and
`ever_balance_90` for the lower RMS floor and a 90% balance requirement.

An episode spans the first to the last consecutive qualifying observation.
An isolated sample has span zero. Entry and exit between samples are unknown,
and episodes shorter than ten units may escape detection. Each median uses
the longest observed span per qualifying seed. An episode reaching the last
sample is right-censored. The report illustrates the longest observed primary
episode per field and the corresponding endpoint. The signed angular moments
in each preview have their own display scale. Use the reported RMS to compare
amplitude across frames.

We compare 1.2% excess gain to 2.4% over 1,800 and 900 model time units,
respectively. Both horizons equal 21.6 linear growth times for the critical
waves. A decay control runs 400 units at 1.2% below onset. These seed counts
describe the specified cell and observation schedule. They cannot establish
asymptotic stability, assign durations in seconds or predict human perception.

## Reproduce

Run from the repository root with the [numerical dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions).

```powershell
python -m unittest discover -s tools -p test_bressloff_transients.py
python tools/bressloff_transients.py --out "$env:TEMP/bressloff-transients.json"
Get-FileHash "$env:TEMP/bressloff-transients.json", "reports/bressloff-transients.json"
```
