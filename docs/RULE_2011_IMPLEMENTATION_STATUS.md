# Rule 2011 Implementation Status

Updated 2026-12-12

Rule, Stoffregen, and Ermentrout 2011 is implemented as a separate model
family:

```text
model_family = rule_flicker_ei
generator = rule_flicker
```

It is not represented as a Bressloff orientation-hypercolumn preset. The current
code keeps Bressloff's registry under
`model_family = bressloff_orientation_hypercolumn` and exposes Rule examples
through a separate Rule preset registry.

## Implemented First Pass

- Two-population scalar Wilson-Cowan E/I field from Rule equations 1-2.
- Periodic 2D domain with separable normalized Gaussian E and I kernels.
- Flicker stimulus `S(t) = A H(sin(2 pi t / T) - threshold)` with optional
  smooth-step approximation.
- Rule parameter names and millisecond time units.
- Rule presets:
  - `rule_fig4_high_freq_stripes`
  - `rule_fig4_low_freq_hexagons`
  - `rule_fig5_period_doubled_stripes`
  - `rule_fig5_one_to_one_hexagons`
- Qualitative regime report fields:
  - spatial family: `stripe`, `hexagonal`, or `homogeneous`
  - temporal response: `period_doubled`, `one_to_one`, or `mixed`
  - pattern strength
  - `T` and `2T` temporal correlations
- Simulator-backed `rule-sweep` report with:
  - period/amplitude grid points
  - row-major base64 thumbnail frames for website sweep strips
  - peak activity, dominant cycles, spatial family, and temporal correlations
  - stripe, square, and hexagonal Fourier-family scores
  - top spatial modes, mode entropy, and spatial confidence
  - `T`, `2T`, and `3T` temporal correlations with response-period confidence
  - homogeneous periodic-orbit summaries
  - first-pass 2x2 monodromy multipliers for representative spatial modes
- Dedicated `rule-floquet` report with:
  - dense homogeneous-orbit monodromy grid points
  - per-mode 2x2 monodromy trace and determinant
  - source-style +1, -1, and determinant threshold conditions
  - first-pass `sign_change` boundary candidates along beta, period, and
    amplitude grid edges
  - refined beta-axis `boundary_curves` grouped as wave-number-versus-period
    curves for each amplitude and inhibitory-drive setting
  - source-curve comparison fields with configured domain-normalized, raw,
    scale-only, and affine beta-axis normalization diagnostics
  - a report-level Figure 8 fit objective that combines beta residuals, branch
    coverage, continuity, underresolved branches, and +1/-1 period ordering
  - `nearest_margin` candidates that mark closest-to-threshold points for the
    current coarse calibration
- Bounded individual and paired parameter trials around `rule_fig8_source_like`.

The low-frequency preset currently uses a 120 ms qualitative representative
rather than claiming exact reproduction of Rule Figure 5B's 110 ms panel. This
keeps the first pass honest: it demonstrates the intended one-to-one hexagonal
regime while leaving figure-level period/amplitude calibration to later exact
parameter tuning.

## Report Command

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-report --out reports\rule-2011-regimes.json
```

The report format is:

```text
rule-2011-regime-report-v1
```

Generate the first sweep and monodromy report with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --out reports\rule-2011-sweep.json
```

Generate the denser frequency/amplitude map with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --preset-grid dense --out reports\rule-2011-sweep-dense.json
```

Generate the dedicated Floquet calibration surface with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-floquet --out reports\rule-2011-floquet.json --curve-refine-steps 64 --curve-refine-tolerance 0.000001 --validation
```

The default Floquet scan now includes 0.5-4.0 spatial cycles, which produces
first-pass +1 and -1 sign-change boundary crossings and refined beta-axis curve
points. Use `--modes` for an explicit wave-number list, or `--mode-min`,
`--mode-max`, and `--mode-steps` for regular refinement around an observed
crossing.

The Figure 8 calibration command now uses the named
`rule_fig8_source_like` parameter set by default and reports source-style axes:
forcing period in milliseconds, secondary stimulus frequency in Hz, and wave
number in radians per cell. The refined `boundary_curves`
include branch labels, beta bracket widths, Floquet-condition residuals, curve
continuity fields, and a polynomial period-to-wave-number fit. Use
`--curve-refine-steps` and `--curve-refine-tolerance` to densify the targeted
beta-root refinement inside the current sign-change bands without expanding the
whole grid. Each reported bracket is the last bisection interval. Consecutive
periods are linked by closest secant predictions with one-to-one assignment.
A missing period terminates the track. Isolated roots score zero continuity.
This method can miss a tangency or two crossings inside a single beta interval.

The homogeneous solver uses 14 warmup periods as an initial guess and
applies damped Newton shooting to the one-period Euler return map. The
zero spatial mode supplies its exact discrete derivative. Each orbit
records `closure_linf`, `shooting_iterations` and `closed`. A residual
above 1e-9 excludes that sample from the refined curves and leaves a gap
in the Figure 9 grid. Shooting can close unstable orbits, so a small
residual alone says nothing about attraction. The determinant test also
detects reciprocal real multipliers. Only nonreal pairs at the refined
root qualify as complex unit-circle crossings. Raw sign-change candidates
are search intervals and require refinement.

The [source study](https://doi.org/10.1371/journal.pcbi.1002158) describes
Figure 8C at forcing amplitude 0.6 with zero inhibitory stimulation. Scoring
uses only those curves. Other slices remain available for exploration.
Earlier pooled scores should not be compared directly with these results.
The loader checks the output directory first and then the working directory's
`reports/source-curves/` folder. Use `--source-curve-file` for explicit input.

### Numerical checks

`--validation` adds a fixed-parameter section to the Floquet report. It uses
the source-like parameter set even when the main scan uses overrides.

- At 60 and 110 ms a central finite difference of the nonlinear periodic ring
  checks the variational trace and determinant for one spatial cycle. This
  tests linearization on the same Euler orbit. The six time-step and grid
  combinations per period separately check closure and multiplier drift,
  with Gaussian widths scaled to hold the spatial domain fixed.
- Figures 3 and 6 have reduced 1D and 2D probes. Seed and time step vary
  independently. The final four periods supply a mean absolute difference
  from cell zero. This uses a grid average in space.
- Figure 9 has inhibitory fractions 0, 0.3 and 0.6. Each cell reports the
  peak sampled nonzero-mode spectral radius and its spatial frequency.
- Figure 10 evaluates stripe and equal-amplitude hexagon branches of equation
  8 with illustrative coefficients. Stability excludes neutral phases.
- Figure 11 compares paired 64 by 64 fields with coupling 0 and 0.02 at
  55 and 120 ms. Both rate equations receive a convex mixture of left and
  right excitatory convolutions. Reported alignment covers four periods
  after twelve periods of warmup. A low mismatch can also reflect low contrast.

### Independent periodic-orbit check

Run the optional [SciPy check](../tools/rule_crosscheck.py) from the repository
root with NumPy and SciPy installed. Use the unmodified source-like parameter
set and default Floquet grid. The check has its own fixed coefficients and
does not infer command-line overrides from the report.

```powershell
python tools/rule_crosscheck.py
python -m unittest discover -s tools -p "test_rule_crosscheck.py"
```

The script solves the fixed point of the one-period return map by shooting.
It integrates the state and variational equations together with adaptive
DOP853, computes the eigenvalues directly, and refines zeros of
`det(M − sign I)` with Brent's method on an independent 57-mode scan.
It retains the 32-cell Gaussian quadrature, amplitude 0.6 and zero inhibitory
drive so the comparison isolates the orbit and time integration. The tests
also check the analytically solvable unforced, uniform mode.

The 2026-12-12 check found the following crossings in cycles per domain.
The last column reports the maximum absolute difference in spectral radius
across the 15 sampled modes at each period.

| Period | Multiplier | Adaptive shooting | Rust, 0.1 ms step | Max radius error |
|---|---|---|---|---|
| 60 ms | −1 | 1.134635, 1.867039 | 1.120324, 1.877461 | 0.018236 |
| 110 ms | +1 | 1.226283, 1.522603 | 1.209728, 1.537126 | 0.031060 |

Both orbits closed to within 1e-9. All 30 sampled stability decisions agreed.
At one cycle per domain, halving the Euler time step from 0.1 to 0.05 and
0.025 ms reduced absolute radius error from 0.01509 to 0.00756 and 0.00378
at 60 ms, and from 0.00939 to 0.00480 and 0.00243 at 110 ms. The apparent
precision of a beta bisection bracket therefore understates uncertainty in
the continuous-time boundary. This checks two sections of the model only.
It does not establish agreement with the digitized source curves.

The Figure 8 domain/wave-number normalization is now an explicit report and CLI
parameter instead of only a post-hoc affine display fit. The default v5
decision is zero-offset:

```text
source_beta = 0.42868451880191133 * model_beta_cycles
```

This scale is used by source-curve errors and `fit_objective`; raw identity,
best scale-only, and affine beta mappings remain in the report as diagnostics.
Use `--figure8-beta-scale`, `--source-beta-per-model-cycle`, or
`--model-cycles-per-source-beta` to change the domain scale. Use
`--source-beta-modes` or `--source-beta-min/--source-beta-max/--source-beta-steps`
to define the scan in the source Figure 8 beta coordinate.

The Floquet report also reads
`reports/source-curves/rule-2011-fig8-source-curves.json` by default when the
report is written to `reports/rule-2011-floquet.json`. That file contains
public-safe numeric coordinates digitized from the private Rule Figure 8C page
render. The report-level `source_curve_comparison` summary and per-curve
`source_comparison` fields are now the first quantitative validation surface
against the published Figure 8C boundary geometry. The current comparison is a
calibration diagnostic, not a claim of reproduction; remaining error is
expected until the Rule constants, branch coverage, and domain scale are tuned.

Current Figure 8 claim gate:

- `source_curve_comparison.fit_objective.status` must be `scored`.
- All four source branches must have a matched generated branch with overlapping
  period support.
- Domain-normalized beta RMS should be treated as the primary model-domain
  residual; raw, scale-only, and affine mappings stay diagnostics.
- The report now records the explicit diagnostic gate in
  `fit_objective`: domain-normalized beta RMS <= `0.10`, source branch coverage
  `1.0`, generated curve coverage >= `0.95`, overlap point coverage >= `0.75`,
  continuity score >= `0.75`, ordering score `1.0`, and underresolved branch
  fraction `0.0`.
- `fit_objective.calibration_claim_allowed` remains `false`. Passing this gate
  would only mark the comparison as a threshold-accepted diagnostic; a stronger
  calibration claim still needs a separate source-figure review decision.
- Until those thresholds are met and recorded in the report, the website should
  continue to say `diagnostic`, `source-target comparison`, or `calibration
  target`, not `calibrated reproduction`.

### Figure 4 seed comparison

Run `python tools/rule_seeds.py` with NumPy and the release executable.
The [source experiment](https://doi.org/10.1371/journal.pcbi.1002158.g004)
compares random starts on a periodic 40 × 40 field. Our probe uses the
default couplings, amplitude 0.8, no inhibitory drive, random seed
strength 0.04 and seeds 1–8. The amplitude, perturbations and 12-cycle
horizon are diagnostic choices. The script averages non-DC Fourier
power over the last four cycles of the viewer export, at eight samples
per cycle. It combines conjugate modes before choosing the strongest
wavevector. The viewer quantizes activity to 8 bits, so detailed power
estimates can differ from a full-precision field.

| Period | Step | Vertical dominant | Horizontal dominant | Dominant power fraction |
|---|---|---|---|---|
| 55 ms | 0.50 ms | 5 | 3 | 0.475–0.837 |
| 55 ms | 0.25 ms | 5 | 3 | 0.459–0.814 |
| 60 ms | 0.50 ms | 5 | 3 | 0.333–0.700 |
| 60 ms | 0.25 ms | 5 | 3 | 0.265–0.620 |

All 32 runs classify as period doubled. Each seed retains its dominant
direction under time-step refinement. The leading mode always has two
cycles across the domain. No diagonal dominates, and some leading modes
account for less than a third of the power. The results show finite-time
seed sensitivity. They do not establish persistent multistability.

### Figure 8C results on 2026-12-12

At amplitude 0.6 with zero inhibitory drive the coarse multi-amplitude
report matches three distinct source branches across 13 points.
Normalized RMS is 0.11627 and continuity is 0.4583. All three of those
metrics fall short of the target. Comparisons that pooled
multiple drive conditions used a different sample and cannot establish
an improvement in accuracy.

The [dedicated Figure 8C report](../reports/rule-2011-figure8.json)
keeps that amplitude and normalization fixed over the full period axis.
The following commands check the tracked report and repeat the numerical
refinements in a temporary directory.

```powershell
python tools/regenerate.py rule-2011-figure8
python tools/rule_refinement.py
```

| Time step (ms) | Beta samples | Maximum closure error | Normalized RMS | Continuity |
|---|---|---|---|---|
| 0.1 | 41 | 4.77e-13 | 0.05776 | 0.9328 |
| 0.05 | 41 | 6.16e-13 | 0.05761 | 0.9312 |
| 0.025 | 41 | 8.20e-13 | 0.05758 | 0.9312 |
| 0.025 | 81 | 8.20e-13 | 0.05758 | 0.9312 |

All four scans pass the seven existing checks. The tracked scan produces
four branches and 66 points. Sixty lie within the reference intervals.
Three short complex tracks seen with warmup alone disappear when the
orbit is closed. An independent DOP853 check at 20, 23, 26, 29, 32, 35
and 38 ms agrees on all 567 sampled stability decisions. The maximum
spectral-radius discrepancy is 0.01691. These checks use the same domain
normalization and digitized data. An independent justification for the
scale and a review of the reference coordinates remain open.

The [source model](https://doi.org/10.1371/journal.pcbi.1002158) expresses
the spatial frequency as `2π k/L`. The discrete implementation uses 32
cells and excitatory width 2 cells. One model cycle therefore spans a
wave number of `2π/32` radians per cell, or `4π/32` when expressed in
units of the excitatory width. These are different conventions for the
horizontal distance unit. A sensitivity run at 0.1 ms with 161 beta
samples gives the following results.

| Scale per cycle | Matched branches | Overlap points | Normalized RMS |
|---|---|---|---|
| Half the cell-based scale | 2 | 57 | 0.32893 |
| Radians per cell | 2 | 57 | 0.20053 |
| Radians per excitatory width | 4 | 60 | 0.01490 |
| Existing value 0.428685 | 4 | 60 | 0.05776 |

Two conventions meet the diagnostic thresholds. The overlap set changes
when a branch goes unmatched. These data alone cannot determine the
intended spatial units or justify replacing the scale after observing
the fit. Preserve both the raw grid and the stated conversion.

Generate the compact Figure 8 fit-search report with the following command.

```powershell
python tools/regenerate.py --update rule-2011-fit-search
```

The fit report keeps the baseline preset intact and ranks small perturbations
of `tau_e`, `tau_i`, coupling strengths, kernel widths, thresholds, and stimulus
threshold against the same source-curve objective. Remaining budget after
the baseline and individual trials combines the highest-ranked scored changes
to distinct parameters in pairs. Scores are in-sample, with no preset promotion.
On the 61-period, 33-mode fit grid the baseline ranks first among 39 trials.
Four trials meet the thresholds, 31 miss one or more and four lack a
scorable comparison.

The sweep command also accepts explicit lists and regular grids:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --period-min 40 --period-max 160 --period-steps 13 --amplitude-min 0.4 --amplitude-max 1.2 --amplitude-steps 5
```

The sweep and Floquet report formats are:

```text
rule-2011-sweep-report-v1
rule-2011-floquet-calibration-v5
rule-2011-figure8-fit-search-v2
```

This is intentionally separate from:

```text
bressloff-paper-calibration-v4
```

## Deferred

- Paper-calibrated dense sweeps for Rule Figures 3 and 6.
- Validate the domain scale and reference coordinates independently before
  promoting the Figure 8C result. Assess branch matching on sparse grids.
- Independent panel comparisons for Figures 9–11 and nonlinear coefficient
  estimation for Figure 10.
- Exact figure-level calibration of periods, amplitudes, domain size, time step,
  and initial-condition sensitivity.
