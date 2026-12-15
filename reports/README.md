# Reports

The [classical reproduction study](../docs/BRESSLOFF_REPRODUCTION.md) adds
local reports for spectral onset, long runs, nonlinear stability, the Rust
stencil, source conventions and figure registration. These research reports
have no website asset mapping. The atlas reads `bressloff-emergence.json`,
`bressloff-late.json`, `bressloff-registration.json`, `bressloff-domains.json`,
`bressloff-sidebands.json`, `bressloff-relaxation.json`, `bressloff-bridge.json`,
`bressloff-transients.json`, `bressloff-match.json`, `bressloff-period.json`,
`bressloff-episode-grid.json`, `bressloff-detuning.json`, `bressloff-competition.json`
and `bressloff-oblique.json`. Atlas 1.4 also reads `bressloff-alignment.json`,
`bressloff-third.json`, `bressloff-retinal.json`, `bressloff-editions.json`,
`bressloff-exchange.json`, `bressloff-hexagon.json` and `bressloff-rectangle.json`.
These local reports have no public asset mapping.
Atlas 1.5 adds `bressloff-basin.json`, `bressloff-continuation.json`,
`bressloff-bias.json`, `bressloff-multicell.json`, `bressloff-angular.json`,
`bressloff-periodic.json` and `bressloff-center.json` as research reports.
The [center comparison](../docs/BRESSLOFF_CENTER.md) contains aggregate
statistics from archived recreations and fixed model predictions.
Atlas 1.6 adds four local research reports for Figure 38. See
[`bressloff-first.json`](../docs/BRESSLOFF_FIRST.md),
[`bressloff-curvature.json`](../docs/BRESSLOFF_CURVATURE.md),
[`bressloff-beyond.json`](../docs/BRESSLOFF_BEYOND.md) and
[`bressloff-roll-limit.json`](../docs/BRESSLOFF_ROLL_LIMIT.md).
The 1.6.1 source update adds [`bressloff-endpoint.json`](../docs/BRESSLOFF_ENDPOINT.md).
It compares the same 17 gains at three spatial resolutions. The companion
`bressloff-paths.json` tests step size and reverse continuation on 81 sites.
Source package 1.6.2 adds [`bressloff-arc.json`](../docs/BRESSLOFF_ARC.md)
for the turn in gain and the third solution, and
[`bressloff-arc-grid.json`](../docs/BRESSLOFF_ARC_GRID.md) for independent
fixed-gain transfers of the original two solutions. Each note includes
the commands for regenerating its data.
Source package 1.6.3 adds
[`bressloff-arc-refinement.json`](../docs/BRESSLOFF_ARC_REFINEMENT.md),
[`bressloff-arc-mirror.json`](../docs/BRESSLOFF_ARC_MIRROR.md),
[`bressloff-arc-stability.json`](../docs/BRESSLOFF_ARC_STABILITY.md)
and [`bressloff-arc-turn99.json`](../docs/BRESSLOFF_ARC_TURN99.md).
Source package 1.6.4 adds
[`bressloff-oversample.json`](../docs/BRESSLOFF_OVERSAMPLE.md)
and [`bressloff-oversample-stability.json`](../docs/BRESSLOFF_OVERSAMPLE_STABILITY.md)
to separate response sampling from spatial bandwidth.
Source package 1.6.5 adds
[`bressloff-bandwidth.json`](../docs/BRESSLOFF_BANDWIDTH.md)
for spatial and angular refinement and
[`bressloff-bandwidth-stability.json`](../docs/BRESSLOFF_BANDWIDTH_STABILITY.md)
for the comparison of one-cell rates at 117 and 135 modes.
Source package 1.6.6 adds
[`bressloff-double.json`](../docs/BRESSLOFF_DOUBLE.md)
for one disturbance sector on a two-cell strip at 99 modes per cell.
Source package 1.7 adds
[`bressloff-sectors.json`](../docs/BRESSLOFF_SECTORS.md) for the other
directions, selected longer waves and the comparison across cutoffs.
Source package 1.8 adds
[`bressloff-longwave.json`](../docs/BRESSLOFF_LONGWAVE.md) for additional
directions and a continuous quadratic estimate,
[`bressloff-orientation-stability.json`](../docs/BRESSLOFF_ORIENTATION_STABILITY.md)
for the orientation comparison and
[`bressloff-translations.json`](../docs/BRESSLOFF_TRANSLATIONS.md)
for the translation symmetry and aliasing checks.
Source package 1.12 adds the [independent operator check](../docs/BRESSLOFF_CROSSCHECK.md),
[aperture peaks](../docs/BRESSLOFF_APERTURE.md), [nonlinear runs](../docs/BRESSLOFF_APERTURE_RUNS.md),
[odd phase rates](../docs/BRESSLOFF_TRIAD.md), [bias scaling](../docs/BRESSLOFF_SCALING.md)
and [wider spatial grids](../docs/BRESSLOFF_WIDER.md).

Source package 1.11 adds [`bressloff-joint.json`](../docs/BRESSLOFF_JOINT.md)
for the recorrected fine-grid solutions and shifted linear rates. It is
a local study without a paired website asset.

Source package 1.10 adds [`bressloff-connection.json`](../docs/BRESSLOFF_CONNECTION.md)
for the corrected branch, [`bressloff-annulus.json`](../docs/BRESSLOFF_ANNULUS.md)
and [`bressloff-closure.json`](../docs/BRESSLOFF_CLOSURE.md) for conditional
coverage of every nonzero shift, [`bressloff-guard.json`](../docs/BRESSLOFF_GUARD.md)
for independent compressed spectral probes and
[`bressloff-continuum.json`](../docs/BRESSLOFF_CONTINUUM.md) for spatial
and aperture refinement. These are local studies with no paired website
assets. Each linked note gives the replay commands.

Source package 1.9 adds [`bressloff-figure38.json`](../docs/BRESSLOFF_FIGURE38.md)
for the measured transition geometry and field projections,
[`bressloff-gaps.json`](../docs/BRESSLOFF_GAPS.md) for conditional
finite-wave bounds, [`bressloff-spatial-rates.json`](../docs/BRESSLOFF_SPATIAL_RATES.md)
for fixed-direction spatial refinement and
[`bressloff-neutrality.json`](../docs/BRESSLOFF_NEUTRALITY.md) for the
symmetry and quadrature bounds.
[`bressloff-filter.json`](../docs/BRESSLOFF_FILTER.md) checks the
spectral gap used in the two conditional arguments.
These reports have no paired website asset.
See the [period study](../docs/BRESSLOFF_PERIOD.md) for the paired tests.
The [roll audit](../docs/BRESSLOFF_AUDIT.md)
uses the local `bressloff-audit.json` report. The [spatial sampling study](../docs/BRESSLOFF_BRIDGE.md)
uses `bressloff-sampling.json`.

The [temporal comparison](../docs/TEMPORAL.md) uses six local reports,
`temporal.json`, `temporal-controls.json`, `temporal-fields.json`,
`temporal-observations.json`, `physiology.json` and `gain-transfer.json`. Its separate parameter
studies are `drive-sensitivity.json`, `gain-window.json` and `gain-field.json`. None has a
website mirror. The [offline exporter](../tools/portable_temporal.py)
embeds the six display reports only.

The [paired field study](../docs/COUPLED_LAB.md) adds local reports for
the coupled numerical benchmark, time-step and growth checks, questionnaire
analysis, branch continuation, contour refinement, driven-field solutions
and the NeuralField inventory. The portable subset is built with
`tools/laboratory.py` and uses generated masks and group summaries.
Only [laboratory.json](../viewer/laboratory.json) from that group and its
viewer files have a public mirror.

This folder holds reproducible model reports generated by the Rust executable
and six separate local [independent checks](../docs/INDEPENDENT_CHECKS.md).
The latter are `bressloff-holdout.json`, `rule-independent-validation.json`,
`nicks-independent-validation.json`, `localized-validation.json`,
`empirical-validation.json` and `recreation-checks.json`. These Python reports
support the local validation viewer. They have no paired public website assets.

The canonical Rust commands are in [tools/regenerate.py](../tools/regenerate.py).
Build with Cargo in release mode, prepare the [local reference targets](figure-targets/README.md)
and run `python tools/regenerate.py`. Use a report key such as
`rule-2011-fit-search` to select a subset. The checker compares generated
outputs in a temporary directory before any opt-in update. A missing target
prevents replacement of the corresponding reference report. A general checkout
can run the Rust tests and view the committed diagnostics without private data.
The [paired example report](exploratory-fields.json) is local to this viewer.

Before pushing report or website asset changes, run the repo-level verification
wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File tools\verify.ps1
```

It checks Rust formatting/tests/clippy, website JavaScript syntax, whitespace
diffs, and report-to-website asset hash synchronization.

Regenerate the current paper-preset calibration report with:

```powershell
python tools/regenerate.py --update paper-calibration
```

Generate public-safe Bressloff figure-geometry still targets with:

```powershell
python tools/regenerate.py --update figure-targets/bressloff-generated-stills
```

This writes `format: bressloff-generated-figure-stills-v3` under
`reports/figure-targets/`. The report contains normalized generated still frames
for Figures 29-36 plus radial, angular, edge, active-fraction, and dominant-angle
metrics. It also includes public-safe comparison fields. Source paper scans and
crops remain private; numeric profiles can be generated locally with
`tools/extract_bressloff_source_profiles.py` and matched via
`--source-profile-dir private\figure-targets\derived-v2`.

The current private Bressloff source-profile pass covers the Figure 29-36
visual-field presets. The report now includes `acceptance_policy`,
`calibration_claim_allowed=false`, per-still `acceptance` blocks, source-angle
residuals, and `threshold_accepted_still_count`. Treat populated residuals as
source-target diagnostics; the current threshold gate is deliberately stricter
than the first-pass renderer and does not permit calibration language.

Orientation-channel payloads are intentionally generated on demand because they
can become large. Example:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe export --paper-preset fig31_square_even --export-orientations --out reports\fig31-square-even-orientation.json
```

The current calibration file uses `format: bressloff-paper-calibration-v4`.
It distinguishes these levels:

- `rendered_contour_mode`: whether the preset was rendered as contoured
  orientation activity or non-contoured scalar activity.
- `rendered_pattern`: the explicit planform drawn by the preset.
- `selected_family` / `selected_pattern`: the same-lattice amplitude-equation
  branch choice for that preset.
- `global_selected_family` / `global_selected_pattern`: a diagnostic cross-lattice
  score winner. This is useful for debugging but should not be read as the paper
  figure's branch-selection result.
- `stability_reports`: non-rendering checks for the Fig 37-40 coefficient and
  bifurcation targets plus the current rhombic-angle diagnostic.

For single-map non-contoured figure presets, calibration checks the scalar
rendered target and contour mode. Branch-selection fields are still exported for
diagnostics, but they are not treated as the visual figure target.

Review statuses in this report mean the explicit rendered target is available
but some branch-selection diagnostic still needs calibration. The known cases are
the square/cobweb branches, the `hex_pi` phase partner, and the odd triangular
hexagonal branch whose source discussion depends on higher-order terms.

The Bressloff calibration report carries
`model_family: bressloff_orientation_hypercolumn` metadata.

Rule 2011 uses a separate report command and format:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-report --out reports\rule-2011-regimes.json
```

The Rule report uses `format: rule-2011-regime-report-v1` and
`model_family: rule_flicker_ei`. It checks qualitative seeded regimes for
spatial family and temporal response mode.

The first Rule sweep report is generated separately:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --out reports\rule-2011-sweep.json
```

The denser website/analysis map is generated with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --preset-grid dense --out reports\rule-2011-sweep-dense.json
```

It uses `format: rule-2011-sweep-report-v1` and
`model_family: rule_flicker_ei`. It includes period/amplitude grid points,
website thumbnail frames, Fourier-family scores, top spatial modes, temporal
confidence diagnostics, homogeneous-orbit summaries, and first-pass monodromy
multipliers. It is still a qualitative implementation report, not an exact
reproduction of Rule's published stability boundary figures.

The [Figure 8C comparison](rule-2011-figure8.json) uses 61 periods from
20 to 150 ms at a single drive. Its 66 generated points include 60 within
the four reference intervals. See [the numerical checks](../docs/RULE_2011_IMPLEMENTATION_STATUS.md)
for shooting residuals, time-step sensitivity and the role of the beta scale.

```powershell
python tools/regenerate.py rule-2011-figure8
python tools/rule_refinement.py
```

The broader Floquet map covers several amplitudes on a coarser period grid.
Generate it with the following command.

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-floquet --out reports\rule-2011-floquet.json --validation --curve-refine-steps 64 --curve-refine-tolerance 0.000001
```

It uses `format: rule-2011-floquet-calibration-v5` and
`model_family: rule_flicker_ei`. It exports homogeneous-orbit monodromy
margins over the dense grid plus `boundary_candidates`. The default
`parameter_set` is `rule_fig8_source_like`, which names the current Rule
Figure 8 source-like constants (`tau_e = 10`, `tau_i = 20`, `aee = 10`,
`aei = 12`, `aie = 8.5`, `aii = 3`, `theta_e = 2`, `theta_i = 3.5`,
`sigma_e = 2`, `sigma_i = 5`) while preserving explicit CLI overrides. The mode
grid defaults to 0.5-4.0 cycles, which is low enough to expose first-pass Rule
Figure 8-style boundary crossings.

The v5 report makes the Figure 8 wave-number normalization explicit through
`wave_number_normalization`. By default it uses the zero-offset domain decision
`source_beta = 0.42868451880191133 * model_beta_cycles`; the old affine fit is
kept as a diagnostic because a nonzero wave-number offset is not a model-domain
normalization. Use `--figure8-beta-scale`, `--source-beta-per-model-cycle`, or
`--model-cycles-per-source-beta` to change that decision. Use
`--source-beta-modes` or `--source-beta-min/--source-beta-max/--source-beta-steps`
to specify the Floquet mode scan on the source Figure 8 beta axis.

`boundary_curves` contains beta-axis roots refined from adjacent mode sign
changes, normalized to source-style axes as wave number versus forcing period.
Each curve carries a branch label (`+1 one-to-one` or `-1 period-doubling`),
condition residuals, beta bracket widths, period-gap continuity fields, and a
small polynomial fit from forcing period to wave number. Use
`--curve-refine-steps` and `--curve-refine-tolerance` for denser targeted
refinement around the current beta sign-change brackets without rerunning a
larger global grid.

If `reports/source-curves/rule-2011-fig8-source-curves.json` is present, the
Floquet command also writes `source_curve_comparison` and per-curve
`source_comparison` fields. These compare each generated branch against the
best-overlapping digitized Figure 8C source branch of the same kind. The
committed source-curve file contains only public-safe numeric coordinates; the
private page render and QA overlay remain under `private/`. Use
`--source-curve-file <path>` to override the source data or
`--no-source-curve-comparison` to disable this comparison.

The v5 report-level `source_curve_comparison` also includes:

- `domain_beta_mapping`: configured zero-offset model-domain normalization used
  by source-curve errors and the fit objective.
- `raw_beta_mapping`: identity generated-beta to source-beta mismatch.
- `scale_only_beta_mapping`: best scalar generated-beta normalization.
- `affine_beta_mapping`: best affine generated-beta normalization.
- `fit_objective`: a lower-is-better score combining domain-normalized beta
  residuals, source branch coverage, generated curve coverage, continuity,
  underresolved branch penalties, and `-1`/`+1` period ordering. It also records
  explicit acceptance thresholds and `calibration_claim_allowed = false`;
  current rows are diagnostics until all threshold checks pass together.

Run the compact search over individual parameters and constrained pairs.

```powershell
python tools/regenerate.py --update rule-2011-fit-search
```

This writes `format: rule-2011-figure8-fit-search-v2`. It ranks trial constants
around `rule_fig8_source_like` without promoting any trial into a named preset.

Each mode row exports the 2x2 monodromy trace, determinant, and the three
source-style threshold conditions:

- `plus_condition = 1 - trace + determinant`
- `minus_condition = 1 + trace + determinant`
- `determinant_condition = 1 - determinant`

Candidates marked `evidence: sign_change` are adjacent beta, period, or
amplitude grid edges where one of those conditions changes sign. Candidates
marked `evidence: nearest_margin` are closest-to-threshold markers for the
current coarse calibration and should be read as visual guidance, not final
Rule Figure 8 boundaries.

Driven-input neural-field reports are generated separately from the Bressloff
and Rule formats. The public-safe registry is generated with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe driven-registry --out reports\driven-neural-fields-registry.json
```

It writes `format: driven-neural-fields-registry-v1` and records implementable
examples for `mackay_localized_input`,
`spatial_forcing_orthogonal_response`, and
`localized_time_periodic_input`.

The first generated MacKay localized-input diagnostic report is generated with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe mackay-report --out reports\mackay-localized-input.json --n 112 --iterations 48
```

It writes `format: mackay-localized-input-report-v2` and includes generated
input/output thumbnails, fixed-point residuals, zero-crossing metrics,
validation flags, and a Gaussian-only diagnostic control. It is a first-pass
diagnostic report, not a source-figure reproduction claim. Current project
decision: keep MacKay diagnostic-only until a source-derived numeric target is
extracted; do not promote localized-input visual similarity to source-target or
calibration language.

The first generated Bolelli-Prandi localized time-periodic input diagnostic is
generated with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe bolelli-report --out reports\bolelli-time-periodic-input.json
```

It writes `format: bolelli-time-periodic-input-report-v6` and includes generated
1D profiles, period-lock residuals, response phase, half-max stripe-width
metrics, equation-derived principal-pole width comparisons, and frequency-sweep
rows for localized Heaviside flicker. It is a source-target diagnostic report,
not a calibrated source-figure reproduction claim. The pole comparison now
names an accepted source-side width convention using the source Fourier
residual, adds public-safe source-equation Figure 5 curve samples for the three
source DoG pairs, and adds a generated spatial phase estimate in the same pole
convention when the envelope fit passes the diagnostic quality gate. Generated
half-max support remains an auxiliary renderer metric. True source-panel
digitization belongs only to a later plot-image comparison layer; this report is
source-equation comparison.

The first generated Nicks orthogonal-response amplitude diagnostic is generated
with:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe nicks-report --out reports\nicks-orthogonal-response.json
```

It writes `format: nicks-orthogonal-response-report-v7` and includes generated
cortical forcing/response frames, an inverse-log-polar response frame,
wavevector detuning metrics, orthogonality error, amplitude-equation residuals,
equation-derived 2:1 wavevector target comparisons, Appendix-B kernel-derived
coefficient diagnostics, source-equation Figure 8 boundary curves, a public
residual field over the source grid, explicit source-derived Figure 8
acceptance-policy fields, residual thresholds, parameter-grid region checks,
and validation flags. It is a source-target diagnostic report, not a calibrated
source-figure reproduction claim.

Driven-input reports should contain generated outputs and derived numeric
metrics only. PDFs, paper figure crops, page renders, and private extraction
notes remain under ignored `private/papers/`.
