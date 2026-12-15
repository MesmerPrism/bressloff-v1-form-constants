# Independent tests of spatial forcing and localized inputs

The [numeric report](../reports/nicks-independent-validation.json) contains two
separate experiments. Each has its own model family, source and claim level.
Neither model has passed a source-figure calibration test. The report stays
in this repository and has no website mapping.

Run with Python 3.10 or later, NumPy and SciPy from the repository root.
A single BLAS thread avoids overhead in the adaptive integrator.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/test_nicks_validation.py
python tools/nicks_validation.py --out "$env:TEMP/nicks-independent-validation.json"
```

The optional `--section` choices are `amplitude`, `field`, `localized` and
`all`. Omit `--out` for standard output. Numerical roundoff and differences
in FFT and ODE implementations can affect the final digits, particularly
when activity is already negligible. Check residuals and classifications
before replacing the tracked output.

## Nicks, Cocks, Avitabile, Johnston and Coombes

[The 2021 paper](https://doi.org/10.1137/20M1366885) and
[the published text at VU](https://research.vu.nl/ws/files/153185550/Understanding_sensory_induced_hallucinations_From_neural_fields_to_amplitude_equations.pdf)
supply the field equations, amplitude equations, kernel, figure parameter
sets and numerical method. The independent Python implementation reads no
Rust output. It does not digitize any of the published plots.

### Figures 5–7

The stationary calculations use the lower positive sigmoid steepness
satisfying the critical slope condition. This choice matters when the
threshold is nonzero and the slope equation admits two positive solutions.
The formulas use equations 4.17–4.20 and Appendix B. For each nontrivial
branch the calculation checks both amplitude residuals and evaluates the
two eigenvalues of the real amplitude Jacobian. A negative largest
eigenvalue indicates stability **to uniform amplitude perturbations**.
The calculation allows the second amplitude to carry the relative sign.
The continuous translation phase is outside this stability check.

The `figures5_and_6` array samples detuning fractions from 0.01 to 1.99
and drive strengths from −2 to 2. These sampling choices define an
independent diagnostic grid. A null row marks a singular eliminated mode
in the reduction. Interpreting a singularity as a region of absence would
misstate the model. At zero threshold the quadratic coefficient vanishes,
so that term drops out. Each integer mask adds these independent bits.

| Bit | Meaning |
| --- | --- |
| 1 | Rectangle exists |
| 2 | Oblique state exists |
| 4 | Rectangle has strictly negative amplitude eigenvalues |
| 8 | Oblique state has strictly negative amplitude eigenvalues |

Use the threshold 0.15 panel for Figure 6. At detuning 0.75 the Figure 7
exchange occurs at `epsilon² delta ≈ 0.5065064` for unit forcing, and at
`gamma ≈ 0.5922926` for `epsilon² delta = 0.3`. The two independent scans
include the trivial state's leading eigenvalue and the two nonzero branches
where they exist. The reported exchange values use the analytic equality,
so they need not coincide with a sampled row.

### Figure 9

This experiment uses the balanced **one-dimensional** kernel, adaptation
strength 5, time scale 1, critical frequency 2, and the Figure 9 detuning
which gives `Lambda = 43/225`. The travelling branches use squared
amplitude imbalance `t = (A²−B²)/(A²+B²)` as the continuation parameter.
Write `a + ib = Phi1`, `c = Phi4`, `q = 1/(tau omega)`, and `w = w_hat(k0)`.
Eliminating the free phase drift in equations 4.23 and 4.24 gives

```text
S = Lambda / (w (a + q b (1+t²)/2))
A² = S (1+t)/2
B² = S (1−t)/2
gamma exp(i psi) = 2 w A B (c−a − i b t)
```

The solver includes both signs of the drive, both orders of the
amplitudes and the two standing-wave phases. It substitutes each point
back into both complex evolution equations, computes phase difference
speed, and estimates a three-variable Jacobian with centered differences
after removing the free difference phase. The largest real part refers
to this reduced system only.

At zero threshold the travelling branch meets the standing branch at
`|gamma| ≈ 0.1911111`. At threshold magnitude 0.05 the corresponding value
is about 0.1518367. The nonzero imaginary cubic coefficient then gives
nonzero phase shifts for unequal amplitudes. The computed branches solve
the complex equations to roundoff. This does not independently confirm
every branch in the published XPPAUT diagram. In particular a constant
phase sum of zero or π would require `b t = 0` in the relation above
for nonzero amplitudes. The extra fixed-phase unequal-amplitude labels
at nonzero threshold remain unresolved.

### Figure 10 and Appendix C

The reference configuration uses a balanced two-dimensional radial kernel,
`sigma = 0.8`, sigmoid steepness 2, threshold 0.05 and unit cosine drive
multiplied by 0.5 on the specified half of the domain. The adapting rows
use gain 0.14 and time scale 10. The cosine frequency is the nearest
periodic mode to twice the kernel's peak wavenumber. This frequency,
initial random perturbation and final time 128 are numerical choices.
The paper's captions specify domain sizes and forcing directions. They
do not fully specify the initial state or input waveform for those runs.

The independent solver uses periodic Fourier convolution and SciPy RK45
on 64², 128² and 256² grids. The largest grid matches Appendix C's sample
count. Forcing, analytic gain, DC response and the sign of the adaptation
term can be checked without fitting any patterns. Equation 3.5 gives

```text
w_hat(k) = 2π [(1+sigma² k²)^(-3/2) − (1+k²)^(-3/2)]
max w_hat ≈ 0.7780667471, at k ≈ 0.9121143
```

The kernel removes the constant firing rate and the sigmoid's global
Lipschitz bound is 0.5. Let `E = (mean(u²) + g tau mean(a²))/2`.
The adaptation cross terms cancel when differentiating this energy.
For any half-space mask bounded by one, the recurrent gain and
multiplicative input together imply

```text
dE/dt ≤ −(1 − 0.5 − 0.5 max w_hat) mean(u²) − g mean(a²)
      ≤ −0.1109666264 mean(u²) − g mean(a²).
```

Thus **the stated balanced conventions force decay**, including with
adaptation. A different seed, grid or forcing frequency cannot by itself
give persistent stripes under this bound. All twelve baseline runs
decayed below a final RMS of 4 × 10⁻¹². The report records both a
continuous-time energy bound and a numerical check of the derivative
at solver evaluations. Machine precision and integration tolerances
limit endpoint comparisons with exponentially small bounds.

The published Figure 10 caption and the local manuscript agree on the
listed gains and domain dimensions. Equations 2.1–2.5 and 3.3–3.5 specify
the field, sigmoid and continuous transform. The implementation uses
angular frequencies `2π j/L`, with the inverse FFT providing the grid
normalization. A sampled spatial kernel needs the cell area once. The
analytic multiplier already includes the spatial integral. Applying a
second cell-area factor or an extra factor of `2π` would change the model.
The numerical checks found no missing factor in the Rust convention.

For a sustained field, at least one premise of the decay estimate must
fail. With all other quantities fixed, the sufficient decay test can
only be lost at recurrent scale ≥ 1.2852, sigmoid steepness ≥ 2.5704,
or peak multiplicative drive ≥ 0.6109. These are individual necessary
conditions for losing the bound, not pattern-onset predictions. Nonzero
kernel DC or an additive stimulus also invalidates the zero-state argument.
Neither the publication nor these controls identify which convention
generated the reported patterns. The original implementation remains
the missing evidence.

The sensitivity runs change one factor at a time. Direct sampling of a
minimum-image kernel can leave a nonzero DC component, especially on
narrow periodic domains. A recurrent gain of 3 or drive of 0.9 also
changes the energy argument. These are counterfactual controls. No
modified gain or unbalanced kernel is promoted to the source settings.

The orthogonal statistic averages across the unforced side along the
candidate stripes before measuring variation across them. A candidate
phase velocity uses the dominant nonconstant mode over the final quarter
of the run. Low amplitude, changing mode magnitude, poor phase linearity
or a strict decay bound suppress that estimate. These tests do not
establish a travelling wave in any baseline run. To resolve the Figure 10
discrepancy, the most useful additional evidence would be the original
discrete convolution multiplier, effective forcing profile and code used
to generate the movies.

## Tamekue, Prandi and Chitour

The [journal article, Table 1](https://www.aimsciences.org/article/doi/10.3934/dcdsb.2024135)
and [preprint, sections 2 and 5](https://arxiv.org/pdf/2401.09108)
describe a distinct stationary additive model. A cosine grating is
restricted to one side of a threshold. The response is clipped at 1
above and at `−m` below, with slope `alpha`. There is no travelling-wave
claim for these experiments.

The Table 1 rows use 100 iterations, spacing 0.01 and sampled Gaussian
offsets through 1000 grid points each way. To make the infinite-grid
calculation finite, the implementation repeats the exact sampled grating
period vertically and centers a periodic strip of width 20 on the
stimulus edge. The horizontal period introduces a second distant edge.
The report compares spacing 0.02 and widths 20 and 30. The probe for
Figure 8 uses the published odd control parameters. The clipping sweep
samples the Figure 9 parameter axes and records responses without
assigning perceptual labels.

Measurements exclude the near-edge band of three inhibitory standard
deviations and stop four units from the edge. For horizontal forcing the
orthogonal statistic measures variation in the horizontal direction
after averaging vertically. The parallel statistic reverses those roles.
The report retains both powers, the RMS values and the actual
fixed-point defect after the stated iteration count.

The printed Table 1 values for `mu0` appear to omit the slope factor
in equation 2.5. Recomputing `1/(alpha ||omega||₁)` gives about
3.846, 2.500, 1.282 and 0.400 for Figures 10–13. Consequently only the
first two rows satisfy the sufficient contraction test with the stated
coupling. Numerical convergence can still occur outside that bound.
Rows 10–12 reach roundoff-level fixed-point defects in 100 iterations.
Row 13 retains a defect around 1.48 × 10⁻⁴ after 100 iterations. At
1,000 iterations its defect drops to 1.04 × 10⁻¹³ at spacing 0.01 and
8.88 × 10⁻¹⁶ at spacing 0.02. The longer runs give respective orthogonal
RMS values of 0.6323 and 0.6335. This establishes finite-grid residual
convergence in this setup. It does not show uniqueness or convergence
to an infinite-domain solution.

The Figure 8 odd control gives orthogonal RMS near 1.15 × 10⁻¹⁹.
In the first three Table 1 runs the corresponding values are about
0.000103, 0.000287 and 0.000861. With the same coarse spacing and
100 steps, widening the strip changes these by less than 10⁻¹¹.
In the fourth run the change is about 0.003. The effects depend on the
clipping rule, slope, finite boundaries and iteration count. None of
these generated data quantify human experience.
