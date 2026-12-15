# Figure 38 · Do the branches meet, and is the weak decay rate resolved?

**15 December 2026 · Research snapshot 1.16**

At four matched gains, the roll-derived pattern and the hexagon-derived
pattern remain distinct even after optimizing translations, rotations
and reflections. The growing perturbation on the roll-derived branch
can be followed numerically to 10% above onset. For the other family,
increasing spatial resolution still changes the weak decay rate by more
than the project's 0.1% benchmark.

These are results for the reconstructed orientation-hypercolumn model.
They do not identify the original authors' numerical state. See the
[earlier comparison with Figure 38](BRESSLOFF_FIGURE38.md) and the
[1.15 starting fields](BRESSLOFF_FIGURE38_115.md).

## 1. Comparing the two families at equal gain

| Gain above onset | Minimum relative RMS distance, outward rounded |
|---|---:|
| 10% | 60.955% to 60.958% |
| 10.499143% | 61.287% to 61.290% |
| 13.095806% | 62.726% to 62.729% |
| 15.094056% | 63.593% to 63.596% |

The denominator is the RMS of the hexagon-side field at that gain.
The [orbit calculation](BRESSLOFF_ORBIT_DISTANCE.md) covers all translations
on the torus and all 12 lattice symmetries with the associated permutations
of 48 orientation channels. These distances refer to N45 fields. The
square spectral truncation is handled by zero extension. The four samples
leave open a connection elsewhere or a turn between samples.

* The [matched extension](BRESSLOFF_MATCHED_EXTENSION.md) followed the
  hexagon-side field from 10% to the first shared endpoint. The
  [forward continuation](BRESSLOFF_SWITCHED_FORWARD.md) added 46 steps on
  the switched branch. The [later matches](BRESSLOFF_MATCHED_FORWARD.md)
  compare the families at steps 26 and 46 using the attained gains.
* The [mode tracking study](BRESSLOFF_SWITCHED_MODES.md) found a growing
  one-cell perturbation at all 24 N25 samples. The [N45 checks](BRESSLOFF_MODE_BRIDGE.md)
  extend that observation to 10%, with mode cosines above 0.994 across
  the resolution change and subsequent gain steps. After translation,
  the independently obtained 10% field agrees with the archived switched
  field to within 5.1 × 10⁻¹³ relative RMS. A shared endpoint within one
  family leaves the connection between families unresolved.

## 2. Why the slow rate still misses the resolution target

At the same weak oblique shift, the [96-orientation solves](BRESSLOFF_ANGULAR_POLISH.md)
gave −3.884741 × 10⁻⁷ at N243 and −3.879126 × 10⁻⁷ at N279. Independent
slope-metric residuals are below 3 × 10⁻¹³. A [second mode](BRESSLOFF_ANGULAR_NEIGHBOR.md)
near −2.13 × 10⁻⁶ is separated from the first on both grids. These checks
do not establish eigenvalue ordering.

The [integration calculation](BRESSLOFF_MODE_TRANSFER.md) holds each
computed field fixed. It estimates the effects of integrating the response
and the angular aperture within the retained Fourier band. Including
these estimates, the [relative change](BRESSLOFF_RATE_BUDGET.md) is
**0.14284% to 0.14668%**, using the finer rate as denominator.
By comparison, the sampled 48-to-96 orientation changes stay below
0.00532% at each fixed N. Finer spatial resolution is the next useful
test. Two finite grids cannot establish the limiting value.

## 3. What the high modes can change

A [scalar relaxation](BRESSLOFF_SCHUR_POSITIVE.md) fails on a specific
plane wave. This rules out that sufficient test. It provides no growing
mode for the physical field.

Keeping the frequency dependence gives a [positive Schur bound](BRESSLOFF_SCHUR_MODES.md)
on the entire complex plane spanned by the two projected translation
directions at 48 orientations. The lower margin exceeds 1.03 × 10⁻⁶ at
both resolutions. At 96 orientations the [rate budget](BRESSLOFF_RATE_BUDGET.md)
also gives a positive margin for the low projection of the polished mode.
The two tests use different normalizations. They allow every high
completion **inside each finite band** for the selected low directions.

A stability proof would still have to control the rest of the low space,
its coupling to these directions, omitted modes, the error in the
stationary field and all Bloch shifts. The estimates use floating-point
arithmetic without directed rounding. No continuum stability or calibration
claim follows.

## Reproduction

The source archive contains the reports, scripts and tests. The generated
arrays are separate. Extract `Figure38-115.zip` and `Figure38-116.zip`
into directories of the same stems and `Figure38-reverse-45.zip` into
`Figure38-connection`. Keep the original `Figure38-115.zip` and
`Figure38-wider-fields.zip` available for hash checks. Run the linked
commands from the project root using NumPy and SciPy, with one BLAS
thread per process. Regenerate into a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest discover -s tools -p test_bressloff_atlas.py
```
