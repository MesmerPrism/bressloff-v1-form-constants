# Periodic solutions and convolution conventions

These two diagnostics use separate fields and parameter sets. The
[generated report](../reports/driven-resolution.json) stays in this
repository. It has no website mapping. Neither comparison establishes
source-figure calibration.

Run from the repository root with Python 3.10+, NumPy and SciPy 1.14+.
The standalone script sets the BLAS and OpenMP thread counts to one.

```powershell
python tools/test_driven_resolution.py
python tools/driven_resolution.py --out "$env:TEMP/driven-resolution.json"
Get-FileHash "$env:TEMP/driven-resolution.json", "reports/driven-resolution.json"
```

Use `--section bolelli` or `--section nicks` for one model. Omit `--out`
for standard output. FFT and iterative solver roundoff can affect hashes
across environments. Compare residuals and branch differences if needed.

## Bolelli and Prandi, Figure 8

[Figure 8 and Remark 4.6](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig8)
give two different firing laws. We test both for the shifted Figure 8
input with the interface at x = 5. We retain the [earlier numerical
choices](../tools/localized_validation.py) of a periodic 20 by 1 domain,
one cycle per spatial unit along y, cell centers along x, y nodes starting
at zero, and temporal frequency 60 radians per unit time. These choices
let us revisit the slow higher-gain runs on the same grids. The source
does not identify which law generated the plotted frames unambiguously.

| Law | Transfer | Bound on recurrent gain |
| --- | --- | ---: |
| Caption | clip(s, −1.5, 3) | 0.47247 |
| Remark | clip(3s, −1.5, 1) | 1.41741 |

For spatial frequency q in cycles per unit, the convolution symbol is
`exp(−0.16 q²) − exp(−0.64 q²)`. Its maximum is
`(3/4) 4^(−1/3)`. Multiplying by the firing law's largest slope gives
the table. With unit decay, a bound below one implies contraction of
differences in the Euclidean norm and uniqueness of the forced periodic
solution on the grid. The higher-gain law falls outside this sufficient
condition. Its failure alone would imply nothing about multiplicity.

### Direct solution of the period equation

Write `u = v + H(x−5) (cos(60t) + 60 sin(60t))/3601`. The subtracted
term solves the uncoupled flicker response exactly. The right-hand side
for v is its negative plus the static input and the convolution of the
instantaneous firing rate of u. We integrate it over one period T by
classical RK4. We solve `P(v) − v = 0` for the resulting period map P.

1. For the initial guess only, average the clipped sinusoidal firing rate
   analytically at fixed v and iterate the resulting spatial fixed point.
   The first start is the static input. The other adds
   `0.3 cos(2π(x−7.5))` on the flickering side.
2. Use GMRES to solve `(Id − K D) Δ = (P(v) − v)/T`, then add Δ to v.
   Here K is convolution and D averages the instantaneous slopes with
   RK4 stage weights. This approximates the Newton matrix to first order
   in T. Every new residual uses the full time-dependent equation.
3. Reintegrate the returned state over one period with twice as many
   steps. A verified row requires an original maximum defect below
   10⁻¹⁰ and a doubled-step defect below 10⁻⁸. The second check detects
   coarse time discretization at clipping transitions. Both integrations
   use RK4, so this is a refinement check within one numerical method.

The [previous runs](../reports/localized-validation.json) stopped at a
6.46 × 10⁻⁷ period defect on the fine grid after 3,000 warm-start periods.
Direct shooting resolves the cycle equation without requiring that a
particular initial-value trajectory reach it in that time.

| Grid | Seed | 24 → 48 steps | 96 → 192 steps | 384 → 768 steps |
| --- | ---: | ---: | ---: | ---: |
| 320 × 16 | 0 | 4.49e−7 | 8.20e−9 | 1.49e−9 |
| 320 × 16 | 0.3 | 1.74e−7 | 1.77e−8 | 5.58e−10 |
| 640 × 32 | 0 | 5.08e−8 | 5.60e−9 | 5.58e−10 |
| 640 × 32 | 0.3 | 5.27e−8 | 3.96e−9 | 2.43e−10 |

Each entry is the maximum absolute difference after reintegrating at the
finer step count. All four 384-step shooting defects are below 5 × 10⁻¹³.
The 96-step linear and caption controls also pass both checks. The unit
tests independently solve the linear problem in Fourier space, including
the spatial modulation of the sinusoidal response.

### Which cycle?

At 384 steps the two starts give phase-zero fields with RMS separation
0.350 on the coarse grid and 0.460 on the fine grid. Subtracting the
known flicker term leaves these differences unchanged. Comparing fresh
starts across grids gives RMS changes 0.0224 and 0.317 respectively after
averaging adjacent fine x samples and restricting to coincident y nodes.
A small period defect alone does not ensure the same solution across grids.

The continuation rows project the 320 × 16 solutions first to 640 × 32
and then to 1280 × 64. Periodic cubic interpolation acts only on the
smooth recurrent part, with the discontinuous input restored exactly.
Each projection initializes a new averaged solve followed by 96-step
shooting and 192-step verification. For each seed the RMS distance to
the interpolated coarser solution decreases, from 0.0222 to 0.00722 for
seed zero and from 0.0587 to 0.00540 for seed 0.3. All four reintegration
defects are below 6 × 10⁻⁹. On 640 × 32 the continued seed 0.3 solution
differs from the fresh start by 0.287 RMS. The numerical evidence
supports multiple candidate periodic responses and sensitivity to
initialization. It does not settle their stability, a continuum limit,
which basin the paper sampled, or uniqueness on the infinite plane.

## Nicks and colleagues, Figure 10

[Equations 2.1–2.5, 3.5, Figure 10 and Appendix C](https://research.vu.nl/ws/files/153185550/Understanding_sensory_induced_hallucinations_From_neural_fields_to_amplitude_equations.pdf)
describe a balanced radial kernel, sigmoid, multiplicative forcing,
periodic domains, a 256 by 256 mesh, FFT convolution and MATLAB ode45.
The caption gives rectangular extents while Appendix C refers to a square
domain. We use the caption extents with the same node count on each axis.
The caption points to movies through the [SIAM supplement](https://epubs.siam.org/doi/suppl/10.1137/20M1366885/suppl_file/supplement.pdf).
That endpoint returned HTTP 403 during this review. A search of the
[lead author's publication list](https://www.maths.nottingham.ac.uk/plp/pmzrs1/),
[coauthor publications](https://www.maths.nottingham.ac.uk/plp/pmzsc/publications.html),
[coauthor repositories](https://github.com/danieleavitabile?tab=repositories),
DataCite and GitHub did not locate the Figure 10 MATLAB implementation.
The code and supplementary material remain unverified.

### What changes with the convolution?

We compare three periodic convolution operators. All use forward FFT
sums and an inverse normalized by the number of grid points. Angular
wavenumbers are `2π j/L` along each axis.

* The analytic multiplier is
  `2π [(1+0.8² k²)^(−3/2) − (1+k²)^(−3/2)]`.
* The nearest-image implementation samples
  `exp(−r/0.8)/0.8² − exp(−r)` at minimum periodic distances. The FFT of
  the samples includes the cell area exactly once.
* The image sum adds periodic copies out to at least 30 decay lengths
  before the same quadrature. Its symbol approaches the analytic one
  with refinement. A small nonzero constant-mode response remains from
  quadrature. Zeroing the nearest-image constant mode gives an additional
  comparison using the measured nonconstant maximum.

| Panel | Nearest-image DC at 256² | Image sum DC at 256² | Nearest-image difference margin |
| --- | ---: | ---: | ---: |
| 10a | 0.000440 | 0.000435 | 0.1111 |
| 10b | 0.249433 | 0.000878 | 0.1009 |
| 10c | 0.001162 | 0.001162 | 0.1104 |
| 10d | 0.445523 | 0.000865 | 0.0942 |

The narrow domains lose substantial inhibitory mass under nearest-image
truncation. This can shift the equilibrium away from zero. The same
calculation still rules out sustained traveling responses there under
the assumptions below.

### Difference bound, including nonzero DC

For two solutions with the same externally prescribed input write
`p = u₁ − u₂`, `b = a₁ − a₂`, and `E = (‖p‖² + g τ ‖b‖²)/2`.
The adaptation cross terms cancel. The sigmoid slope is at most 0.5
for steepness 2. If the multiplier is bounded by `|γ I| ≤ 0.5`, then

```text
dE/dt ≤ −m ‖p‖² − g ‖b‖²
m = 1 − 0.5 − 0.5 max |FFT kernel multiplier|
```

This estimate applies to differences even if DC is nonzero. All tested
128², 256² and 512² operators have positive margins. For steady input a
positive margin implies exponential contraction and a unique equilibrium
of the finite field. For g = 0 the activity alone contracts. With zero
DC, the equilibrium is zero as in the [earlier analytic check](NICKS_VALIDATION.md).
In panels b and d the forcing depends only on x. Translation symmetry
in y then forces the unique equilibrium to be y-independent.

Hence nearest-image truncation, removal of DC and periodization alone
cannot account for persistent traveling stripes with this static bounded
drive. A transient snapshot, a different drive, a recurrent multiplier
with norm at least one, or other changed equations require separate
evidence. Losing this sufficient bound would not by itself establish
pattern formation. Assigning a specific cause requires the actual
forcing array, kernel multiplier or quadrature, integration horizon and
author implementation. No fitted rescaling has been applied.
