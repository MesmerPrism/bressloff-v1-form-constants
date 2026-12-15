# Why the coupled field decays at 11 Hz

The [local sensitivity report](../reports/drive-sensitivity.json) tests
the equations in the [paired field laboratory](COUPLED_LAB.md). It
preserves the [frozen protocol](COUPLED_PROTOCOL.md), predictions and
participant comparisons. This follow-up explores the model after the
original results were known. It does not read observations, fit
parameters or supply a replacement prediction.

## What suppresses growth

At the frozen input, all four uniform starts settle to a one-period orbit
at both frequencies. No higher-period response is needed to explain the
difference. The recurrent excitatory pathway has substantially less gain
at 11 Hz. The mean derivative of its sigmoid drops from 0.1682 at 40 Hz
to 0.0991 at 11 Hz, even though mean E rises from 0.2226 to 0.2379.
The inhibitory derivative also falls, from 0.1570 to 0.0827.

| Spatial growth rate, per second | 11 Hz | 40 Hz |
|---|---:|---:|
| Control, four-second perturbation | −16.06 | −1.96 |
| Coupled, four-second perturbation | −16.00 | +1.44 |
| Control, settled Floquet rate | −16.08 | −2.20 |
| Coupled, settled Floquet rate | −16.01 | +1.22 |
| Coupled, replacing the Jacobian by its time mean | −32.20 | +1.35 |

The leading modes are (1, 1) and (3, 1), respectively. The frozen
orientation feedback adds about 0.07 per second to the 11 Hz Floquet
rate and 3.42 per second at 40 Hz. In the constant-Jacobian calculation,
using the 11 Hz excitatory slope with the 40 Hz inhibitory slope gives
−36.39 per second. The converse gives +13.22. This isolates the influence
of each mean slope in a linear control. Time ordering of the coefficients
also matters, particularly at 11 Hz. The averaged calculation cannot
replace propagation along the orbit or identify a physiological cause.

## When the ordering changes

The input is B + D S(50(sin(2πft) − c)), with time t in seconds.
D is the effective pulse height in the coupled protocol. B is an additive
excitation offset and can be negative. The baseline uses D = 0.8, B = 0
and c = 0.8. The 165-point grid holds c fixed, steps D from 0.2 to 1.6
by 0.1 and B from −0.25 to +0.25 by 0.05. Another 36 points fill the
D = 0.30–0.50, B = 0–0.10 rectangle at 0.025 spacing. Nine threshold
changes are tested at fixed pulse height and at fixed time-mean input,
using 4,096 phases to calculate the mean pulse fraction.

Across 219 settings the coupled four-second rate is positive in 32 at
11 Hz and 119 at 40 Hz. **All 32 grow at both frequencies.** The 11 Hz
rate exceeds the 40 Hz rate at 29 settings. In 23 of those both decay.
The remaining six cases appear below. Counts describe the chosen sampling
grid and carry no population interpretation.

| D | B | 11 Hz rate | 40 Hz rate |
|---:|---:|---:|---:|
| 0.2 | 0.20 | 4.46 | 3.10 |
| 0.3 | 0.20 | 4.70 | 3.28 |
| 0.4 | 0.20 | 4.28 | 3.53 |
| 0.5 | 0.20 | 4.08 | 3.88 |
| 0.6 | 0.20 | 4.89 | 4.37 |
| 0.6 | 0.25 | 6.93 | 5.56 |

At zero offset, changing pulse height alone never produces positive
11 Hz growth. D = 0.35 and 0.375 reverse the ordering while both rates
stay negative. At B = 0.05, D = 0.425 and 0.45 give positive 11 Hz rates
but stronger growth at 40 Hz. Equal-mean changes to the smooth pulse
fraction from about 9.5% to 50% move the coupled 11 Hz rate from
−19.37 to −0.40. All nine equal-mean cases retain stronger 40 Hz growth.

The control without feedback shows four cases of 11 Hz growth with 40 Hz
decay. Three retain these signs on the settled orbit at (D, B) = (0.45,
0.05), (0.35, 0.075) and (0.375, 0.075). At (0.425, 0.05) the four-second
11 Hz rate is +0.010 and the Floquet rate is −0.138. A transient can
change the sign close to onset. The corresponding coupled comparison
has no such selective 11 Hz window on this grid.

The [gain follow-up](TEMPORAL.md#how-much-orientation-feedback-is-compatible-with-frequency-selection)
also starts from the settled cycles. This finds a fourth candidate at
(0.4, 0.075), where the 40 Hz finite rate is positive but its Floquet
rate is negative. The 80 Hz and constant-input controls rule it out.

## Locking and initial states

Each frequency uses four homogeneous starts. The report tests orders
1–8 after 12 seconds by comparing eight consecutive stroboscopic samples
to their shifted copies. The maximum state difference must be below
10⁻⁷. A higher-order cycle whose phases coincide under a smaller shift
within 10⁻⁴ remains unclassified. Starts on the same cycle up to a
cyclic shift within 10⁻⁴ share a group. Order zero indicates an
unresolved recurrence, which can include a long transient.

| Primary start (0.2, 0.2) | One period | Three periods | Five periods | Unresolved |
|---|---:|---:|---:|---:|
| 11 Hz | 210 | 3 | 0 | 6 |
| 40 Hz | 163 | 0 | 3 | 53 |

No setting produced two distinct classified cycles from these four starts.
All six positive ordering reversals lack a resolved short cycle at 40 Hz
even after the 18-second refinement. Their finite-time rates cannot be
interpreted as asymptotic Floquet exponents.

A separate nonlinear test starts a full 32 by 32 sheet from large axial,
diagonal, oblique, square and uniform-random E perturbations at 11 Hz,
with I = 0.2 and zero orientation state. Over the final four periods of a
four-second run, each baseline mean spatial standard deviation is below
10⁻¹⁵ at both 64 and 128 steps per period. At D = 0.5 and B = 0.15,
the axial, square and random starts give 0.0568, 0.0083 and 0.0697 at
128 steps. The other two remain below 0.00001. Exact spatial symmetries
can exclude unstable modes. The finite window and limited starts cannot
establish or rule out coexisting attractors.

## Numerical checks and reproduction

The [independent solver](../tools/drive_sensitivity.py) samples the
periodic real-space stencils and Fourier transforms them. It advances
the homogeneous state and tangent matrices together with fourth-order
Runge–Kutta. The finite-time rate uses the natural log of the largest
singular value divided by four seconds after a two-second warm-up.
The settled rate uses the log spectral radius per cycle duration.
The nonlinear sheet evolves the feedback combination z = D₁a + D₂b
directly. Its input is (D₁² + D₂²) applied to the blurred E field.

To bound cost, the solver retains 25 nonzero symmetry representatives.
For each other mode, the largest eigenvalue of the symmetric part of
the Jacobian is at most −41.45 per second. The bound follows from
convexity of that eigenvalue and evaluation at the four corners of the
two sigmoid derivative ranges [0, 0.25]. All computed maximal rates
exceed that bound. The 128-step runs recover the four
[baseline rates](../reports/coupled-growth.json) within 3 × 10⁻¹⁴ per
second. Doubling the step count for 16 selected settings, including
all six positive reversals, changes both arms' rates by less than
0.000051 per second. Refinement covers a subset of the grid.

The report stores paired settings under `rows`. Each frequency entry has
a `finite` block and a `periodic` block. Check `locks` before using the
latter. A missing periodic rate means the primary start did not pass the
recurrence test. This report stays local and has no website mapping.
Run from the implementation repository with NumPy and SciPy installed.
The full calculation takes several CPU minutes.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/drive_sensitivity.py --out "$env:TEMP\drive-sensitivity.json"
Get-FileHash "$env:TEMP\drive-sensitivity.json", reports/drive-sensitivity.json
python -m unittest discover -s tools -p "test_drive_sens*.py"
```
