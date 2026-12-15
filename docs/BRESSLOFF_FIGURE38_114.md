# Figure 38 · Do the two families of patterns meet?

**15 December 2026 · Research snapshot 1.14**

Two different stationary patterns persist at 10% above onset in this numerical
model. One traces back to a hexagon. The other emerges from a symmetry change
near a roll. The calculations leave open whether the families join elsewhere
along the proposed RA branch in [Figure 38](BRESSLOFF_FIGURE38.md).
The original schematic has no calibrated gain scale. Percentages below measure
gain relative to onset in our realization of the model.

## What distinguishes the patterns

The three principal waves have complex amplitudes A₁, A₂ and A₃. Translating
the whole pattern changes the individual phases but leaves the product
A₁A₂A₃ unchanged because the three wave vectors sum to zero. A product that
changes from negative to positive must either pass through zero or leave the
real axis. The second possibility motivated the search for a branch that
breaks inversion symmetry. We call it the switched branch.

On the hexagon side the gain turns near 0.06405% above onset. The three
amplitudes become equal near 0.07097%, where the field agrees with an
independently solved zero-phase hexagon to 1.37 × 10⁻⁸ in relative L².

See the [connection report](BRESSLOFF_CONNECTION.md), [JSON](../reports/bressloff-connection.json),
[atlas comparison](../viewer/reproduction.html#papers), [refinement view](../viewer/reproduction.html#robustness),
and [WIDER report](../reports/bressloff-wider.json).

## Following the switched branch

![Phase of the three-wave product with a detail of its closest approach to minus pi over two](BRESSLOFF_PHASE_PLOT.svg)

Here N counts retained spatial modes per direction. The angular grid has
48 preferred orientations. Normalized α measures displacement along the
symmetry-breaking direction, scaled to the N = 25 grid.

The [odd-trace](BRESSLOFF_ODD_TRACE.md), [phase-path](BRESSLOFF_PHASE_PATH.md),
and [odd-arc](BRESSLOFF_ODD_ARC.md), with JSON reports for
[odd-trace](../reports/bressloff-odd-trace.json),
[phase-path](../reports/bressloff-phase-path.json), and
[odd-arc](../reports/bressloff-odd-arc.json), follow the
[switch](BRESSLOFF_ODD_SWITCH.md) near Y = 0.0114554. The odd arc reaches
normalized α = 12 with nonzero amplitudes and
phase −1.5808 radians. The phase path reaches −1.8 and matches the odd-arc
state at −1.939118. The phase-constrained solve at −1.5 failed.

The [phase-turn](BRESSLOFF_PHASE_TURN.md) report resolves a phase extremum near
normalized alpha 19 on both N25 and N31. The phases are −1.5726559701 and
−1.5726610071, about 0.00186 radians from −π/2. Gain remains increasing and
the smallest wave magnitude at the turn is about 0.06567. The phase turns
back before reaching −π/2 in the samples. No gain fold appears there.
The [phase-turn JSON](../reports/bressloff-phase-turn.json) records
the finite-grid limits.

The [positive-extension](BRESSLOFF_POSITIVE_EXTENSION.md) arm remains
positive-product. Its X/Y ratio peaks near 1.969379 at X = 0.0625 and falls
to 1.940318 at X = 0.10, while gain excess rises from 0.00272594 to 0.0192105.
The leading odd rate after removing translations stays negative.
See its [JSON](../reports/bressloff-positive-extension.json).

## Why the first approach stalled near 10%

The [endpoint study](BRESSLOFF_ODD_ENDPOINT.md) found that sampling the
nonlinear response on a 3N grid could move the residual across the 10⁻¹⁰
acceptance threshold. Using 5N for both the stationary equation and its
Jacobian brought the switched solution to 10% above onset. At N = 31 the
3N defect there was 1.95 × 10⁻¹⁰. Rechecking on 7N gave 1.00 × 10⁻¹⁵.
At N = 39 the 7N check gave 1.22 × 10⁻¹⁵. The phases at those resolutions
were −1.57825 and −1.57830 radians. These checks isolate response sampling
at fixed bandwidth. Spatial convergence requires separate evidence.
See the [endpoint data](../reports/bressloff-odd-endpoint.json).

The [equal-gain comparison](BRESSLOFF_ODD_COMPARE.md) and its
[data](../reports/bressloff-odd-compare.json) use N = 45 for both families.
For each gain, we sorted the magnitudes of the three principal waves.
Translations cannot change those magnitudes, and sorting allows the most
favorable permutation. The mismatch in just these waves and their conjugates
gives a lower bound on the full RMS distance relative to the hexagon-side field.

| Gain above onset | Switched phase (rad) | Lower bound on relative distance¹ | Switched 5N defect | Hexagon-side 5N defect |
|---|---:|---:|---:|---:|
| 6% | −1.57328 | 48.23% | 1.78 × 10⁻¹⁵ | 9.38 × 10⁻¹⁵ |
| 8% | −1.57572 | 48.10% | 9.95 × 10⁻¹³ | 3.19 × 10⁻¹³ |
| 10% | −1.57836 | 48.16% | 5.23 × 10⁻¹¹ | 2.29 × 10⁻¹¹ |

¹ Rounded down to two decimal places. These are bounds for the sampled
numerical fields. The hexagon-side phase is zero to numerical precision.

An initial run with gain steps up to 0.003 reached a roll at 10% and was
discarded. Two wave magnitudes had fallen below 10⁻¹⁵. With steps of at most
0.001, all 17 steps from the 8.39% seed retained three waves. At 10% the
smallest had magnitude 0.13277. Both 10% solutions satisfy the 10⁻¹⁰
residual criterion but exceed the tighter 1.5 × 10⁻¹² threshold.
The three comparisons distinguish the solutions at those gains. They leave
open a meeting elsewhere, for example after a further turn in gain.

## Stability near the switch

The [switch-stability](BRESSLOFF_SWITCH_STABILITY.md) result separates the
slightly negative soft eigenvalue on the unequal parent, −3.574756 × 10⁻⁸ at
normalized alpha 0.08, from the positive switched-state eigenpair,
1.188436 × 10⁻⁴. The latter establishes a growing disturbance on both
N = 19 and N = 25 near the switch. It says nothing about growth at 10%.
Following the spectrum between states would be needed to identify the two
modes. See the [switch JSON](../reports/bressloff-switch-stability.json).

## Resolution and translation limits

The [tail-envelope](BRESSLOFF_TAIL_ENVELOPE.md) certificate applies only to
the response-variable high block outside `|i|,|j|<=99`, a 199 × 199 retained
spatial square. Its uniform 48-mask bound is 1.001494 and its high-block
margin is at least 0.00301969 for every Bloch shift in the fundamental box.
The bound uses the continuous aperture and a fixed 48-orientation matrix.
A positive low-block margin away from translations and mixed-block control are
still required. The [tail JSON](../reports/bressloff-tail-envelope.json) gives
the exact scope.

The [translation-form](BRESSLOFF_TRANSLATION_FORM.md) and
[shift-increment](BRESSLOFF_SHIFT_INCREMENT.md) use the native
WIDER shift without rescaling and a real translation 2 × 2 trial. The shift
increment is positive on that span at N = 243 and 279, including the
estimated remainders. The projected form nearly vanishes at zero shift.
Lifting the fields to a wider band gives negative trial values even at zero
shift. Those fields have measurable translation-derivative defects after
lifting. A test of physical instability would require correcting the fields
in the larger space and checking the full Jacobian. See the
[translation JSON](../reports/bressloff-translation-form.json) and
[increment JSON](../reports/bressloff-shift-increment.json).

## Doubling the number of preferred orientations

The [angular refinement test](BRESSLOFF_ANGULAR_DEFECT.md) interpolates the
hexagon-side field from 48 to 96 orientations at fixed wave number and gain.
At N = 279 the RMS stationary residual rose from 4.01 × 10⁻¹⁶ to
1.10 × 10⁻⁶. Interpolation alone therefore fails the stationarity check.

The [corrected field](BRESSLOFF_ANGULAR_CORRECT.md) at 96 orientations differs
from the interpolation by 2.63 × 10⁻⁶ in relative L². After four fixed-point
updates and 23 preconditioned Anderson iterations, a fresh evaluation gave
an RMS residual of 6.31 × 10⁻¹⁴ and a maximum of 5.06 × 10⁻¹³, below the
10⁻¹² target. This checks stationarity at one discretization. The growth rates
need to be recomputed at 96 orientations. See the
[interpolation data](../reports/bressloff-angular-defect.json) and
[correction data](../reports/bressloff-angular-correct.json).

The [paired test](BRESSLOFF_ANGULAR_PAIR.md) repeated that solve at N = 243
and obtained a maximum residual of 8.11 × 10⁻¹³ or less. The two corrected
96-orientation fields differ by **0.02416% to 0.02522%** in relative RMS,
bounded using the two correction norms. This clears the 0.1% field criterion
for this pair. The earlier 48-orientation weak growth rate changed by
0.14476% over the same spatial step, exceeding the separate rate criterion.
See the [pair data](../reports/bressloff-angular-pair.json) and
[earlier rate comparison](BRESSLOFF_WIDER.md).

## Reproducibility and limits

The linked studies give individual commands. The generated inputs below
are separate from the source snapshot. For the equal-gain replay, extract
`Figure38-reverse-45.zip` into `replay/connection` or regenerate the fields
with the [connection solver](BRESSLOFF_CONNECTION.md). For the translation
trial, extract `Figure38-wider-fields.zip` into `replay/wider`. The angular
solvers accept the WIDER archive directly.

| Generated input | SHA-256 |
|---|---|
| Figure38-reverse-45.zip | `01570f789edf7a59b1dcf0d8060d0b45e3df2b6179c89570001febda6ca5c061` |
| Figure38-wider-fields.zip | `02f2e2023bad290866121a4016abe1ab3a4ad2259a0d3f511b77783782a994fe` |

These focused checks run from the project root without the large field inputs.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python -m unittest tools/test_bressloff_phase_plot.py tools/test_bressloff_odd_compare.py
python -m unittest tools/test_bressloff_phase_turn.py tools/test_bressloff_odd_endpoint.py
python -m unittest tools/test_bressloff_translation_form.py tools/test_bressloff_shift_increment.py
python -m unittest tools/test_bressloff_angular_defect.py tools/test_bressloff_angular_correct.py
python tools/bressloff_phase_plot.py --out replay/phase.svg
```

Each report uses model family `bressloff_orientation_hypercolumn`, source key
`bressloff-2001` and `calibration_claim_allowed=false`.
