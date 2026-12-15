# Full-field distance to the stationary two-wave branch

The [comparison](../reports/bressloff-match.json) follows the four
120° runs of the [tripled-cell experiment](BRESSLOFF_DOMAINS.md). It
compares all 27 × 27 × 24 field values with the [stationary solution](BRESSLOFF_TWOMODE.md)
at the same 1.2% gain excess. Both use a centered tanh response, the wrapped
kernel and 24 angular samples.

## How close the fields get

All four runs come within **0.38%** of a translated, rotated stationary
two-wave field by time 12,000. The table gives full-field relative errors
as percentages, with no amplitude adjustment. Rotations stay fixed across
the five samples for each seed.

| Field | Seed | Rotation | 1,800 | 3,000 | 6,000 | 9,000 | 12,000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Odd | 11 | 240° | 25.92% | 13.96% | 3.246% | 0.7275% | 0.1858% |
| Odd | 23 | 120° | 41.44% | 27.87% | 6.900% | 1.5932% | 0.3728% |
| Even | 11 | 240° | 53.22% | 23.70% | 0.0858% | 0.0692% | 0.0692% |
| Even | 23 | 120° | 4.37% | 0.457% | 0.0700% | 0.0699% | 0.0699% |

Between times 3,000 and 9,000 the log distance per unit time changes at
−4.92 × 10⁻⁴ and −4.77 × 10⁻⁴ in the odd runs. These slopes are close to
the [leading nontranslation rate](BRESSLOFF_TWOMODE.md) of −4.88 × 10⁻⁴.
The even fields level off near 0.07% error. At 12,000 the nine copies of
each pattern differ from their mean by less than 10⁻⁹ in relative norm.
The optimal scalar gain differs from one by less than 0.0001 in all four
runs. Most of the remaining difference therefore lies within each cell.

Changing the stationary grid from 16 to 20 sites per axis changes the
aligned final references by 0.0031–0.0061%. The simulation grid has only
nine sites per cell axis. On that grid the sampled stationary templates
have relative residual rates of 1.05 × 10⁻⁴ to 3.12 × 10⁻⁴. The simulated
fields themselves have smaller rates of 2.18 × 10⁻⁷ to 1.89 × 10⁻⁶.
The [finer-grid comparison](BRESSLOFF_PERIOD.md) brings the even runs
to about 0.0085% error. The odd runs continue to relax. The evidence
supports a close match in these four runs and leaves exact stationarity
and basin sizes open.

## What the fit measures

Each trajectory starts again from Gaussian noise of standard deviation
0.0001. The script verifies the three modal amplitudes against the relaxation
report at all five times. At 12,000 it also checks the signed preview bytes,
RMS amplitude, critical-mode share and ±10% band share. The comparison uses
the new floating-point fields. The archived previews omit angular components
and quantize the ones they retain.

The stationary solver starts from two equal cosine waves on one 120° cell.
The [comparison script](../tools/bressloff_match.py) aligns a fresh solution
to each snapshot in three steps.

1. Project onto the signed angular eigenvectors at spatial indices (3, 0),
   (0, 3) and (−3, −3). Drop the weakest projection and order the remaining
   pair cyclically. The resulting rotation is 0°, 120° or 240°.
2. Use the two complex arguments in radians as the translations in the
   selected coordinates. A sign reversal adds π to the corresponding phase.
   The signed star fixes the orientation of each coordinate.
3. Evaluate the n = 20 stationary Fourier series at nine sites per cell
   along each coordinate, splitting Nyquist frequencies equally between
   signs. In spatial phase coordinates the rotation cycles x, y and −x−y.
   Rotate the angular channels by the same angle and repeat the field over
   three cells along each axis.

The primary distance `relative_l2` is ‖u − v‖₂ / ‖u‖₂ for simulated field u
and aligned stationary field v. This fixes the phases from the fundamentals
and retains the stationary amplitudes, mean and higher harmonics. It gives
an upper bound on the best distance under continuous translations.
`max_abs` is the largest absolute component difference. The separate
`gain_adjusted_l2` uses the least-squares multiplier `gain` on v.

Averaging the nine copies of each cell site gives the closest repeated
field in the same norm. The distance to this mean, `off_cell_l2`, is a
lower bound for any repeated template. The difference between the n = 16
and n = 20 stationary fields at identical phases, `reference_delta`, is
relative to the n = 20 field. It estimates sensitivity to reference
resolution. Both templates are sampled on the same nine-site grid.

`field_rhs` and `target_rhs` measure ‖−w + μK tanh(w)‖₂ / ‖w‖₂ for w = u
and v on the simulation grid. These are rates per unit time. The sampled
template can have a nonzero rate even when the stationary solve on its
own finer grid has a tiny maximum absolute residual. The nonlinear response
on the coarse grid aliases higher harmonics and continuous translation
symmetry is only approximate.

## Reproduce locally

Run from the repository root with NumPy and SciPy installed. Use
`--reference` to supply a regenerated relaxation report.

```powershell
python -m unittest discover -s tools -p test_bressloff_match.py
python tools/bressloff_match.py --out "$env:TEMP/bressloff-match.json"
Get-FileHash "$env:TEMP/bressloff-match.json", reports/bressloff-match.json
```
