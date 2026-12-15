# Bressloff Future Implementation Plan

Updated 13 December 2026

The [paper draft](../manuscript/README.md), [GPU lab](../viewer/orientation-gpu/README.md),
[bias sweep](BRESSLOFF_SCALING.md), [phase check](BRESSLOFF_TRIAD.md),
[aperture experiments](BRESSLOFF_APERTURE_RUNS.md) and [wider grids](BRESSLOFF_WIDER.md)
are now available for review. Remaining questions include continuation
outside the real triad subspace and uniform continuum error estimates.

The [classical reproduction report](BRESSLOFF_REPRODUCTION.md) supersedes
the results below for the follow-up calculations. The original preset and
Rust image scores remain as the baseline. Five new fitted reconstructions
meet the six criteria. Figure 40 permits either odd hexagons or triangles.
The [longer-period check](BRESSLOFF_SIDEBANDS.md) covers both angular
two-wave states and the [larger-domain study](BRESSLOFF_DOMAINS.md)
measures frequency and orientation from random starts.

The [transient analysis](BRESSLOFF_TRANSIENTS.md) and [stationary comparison](BRESSLOFF_MATCH.md)
now test when illustrated patterns emerge and persist. The [Rust comparison](BRESSLOFF_BRIDGE.md)
introduces a separate periodic solver. The [figure audit](BRESSLOFF_AUDIT.md)
records the journal discrepancies. A [comparison between versions](BRESSLOFF_RETINAL.md)
resolves the parity of the manuscript's 34b. For Figure 38 the
[roll](BRESSLOFF_EXCHANGE.md), [hexagon](BRESSLOFF_HEXAGON.md) and
[unequal-wave](BRESSLOFF_RECTANGLE.md) tests separate scalar and contoured outcomes.

The [grid and period study](BRESSLOFF_PERIOD.md) separates local stability
from selection after a random start. The [square-cell study](BRESSLOFF_EPISODE_GRID.md)
checks which starts pass through a temporary square pattern.
The [40.9° match](BRESSLOFF_ALIGNMENT.md) and the [longer-period state](BRESSLOFF_THIRD.md)
now have full-field tests against separately solved stationary references.

## Validation work package

The [matched starts](BRESSLOFF_BASIN.md) and [sampling study](BRESSLOFF_ANGULAR.md)
vary period, periodic identifications, spatial and angular sampling.
[Continuation](BRESSLOFF_CONTINUATION.md), [offsets](BRESSLOFF_BIAS.md)
and [long waves](BRESSLOFF_MULTICELL.md) limit which Figure 38 statements
survive model changes. Keep the [periodic extension](BRESSLOFF_PERIODIC.md)
and [human image comparison](BRESSLOFF_CENTER.md) separate from the
unforced reference. Both are diagnostics.

The [sector search](BRESSLOFF_FIRST.md) and [phase diffusion](BRESSLOFF_CURVATURE.md)
locate the first instability on the tested grids and describe its angular dependence.
The [larger-gain comparison](BRESSLOFF_BEYOND.md) and [roll refinement](BRESSLOFF_ROLL_LIMIT.md)
show where grid sensitivity limits branch claims.
The [matched endpoint test](BRESSLOFF_ENDPOINT.md) distinguishes two
solutions at identical parameters. The forward paths agree under step
refinement. [Pseudo-arclength continuation](BRESSLOFF_ARC.md) from the
second state turns back to a third solution at 10% above onset. Its
connection to the first path and the [spatial limit](BRESSLOFF_ARC_REFINEMENT.md)
remain open. The [99-site turn](BRESSLOFF_ARC_TURN99.md) connects the
restart with a corrected reflection. All 18 [stability probes](BRESSLOFF_ARC_STABILITY.md)
at 10% find growth on the original sampling grids. With [denser response
sampling](BRESSLOFF_OVERSAMPLE.md), all five 99-site starts reach one
pattern. The [leading rates](BRESSLOFF_OVERSAMPLE_STABILITY.md) approach
zero for shifts and remain negative for the next mode at the finest sampling.
The [resolution study](BRESSLOFF_BANDWIDTH.md) tests nearby and wider
spatial steps and varies orientation count independently. The [one-cell
rates](BRESSLOFF_BANDWIDTH_STABILITY.md) still move with the cutoff.
The [two-cell test](BRESSLOFF_DOUBLE.md) checks one longer-period sector
at 99 modes. The [larger-domain study](BRESSLOFF_SECTORS.md) covers
every new sector of two-, three- and four-cell square repetitions at
99 and 135 modes per side. It also checks selected longer waves and
repeats the two- and 128-cell comparisons at 171 modes.
The [directional calculation](BRESSLOFF_LONGWAVE.md) completes the
8 × 8 tests and estimates long-wave decay at every angle. Separate
[orientation](BRESSLOFF_ORIENTATION_STABILITY.md) and
[translation](BRESSLOFF_TRANSLATIONS.md) checks distinguish angular
resolution from response aliasing. The [finite-wave study](BRESSLOFF_GAPS.md)
bounds higher-order terms on a small annulus and uses convex interpolation
elsewhere. The [exact symmetry argument](BRESSLOFF_NEUTRALITY.md) and
[spatial convergence test](BRESSLOFF_SPATIAL_RATES.md) identify the
remaining spectral assumptions and rate uncertainty.
The [new interpolation](BRESSLOFF_CLOSURE.md) and
[near-zero calculation](BRESSLOFF_ANNULUS.md) cover all nonzero shifts
conditionally. The [shifted polynomial checks](BRESSLOFF_GUARD.md) test
the compressed gaps. The [diagram comparison](BRESSLOFF_FIGURE38.md)
rules out literal threshold matching. [Corrected continuation](BRESSLOFF_CONNECTION.md)
reaches a hexagon numerically.

Next, bound missed leading eigenvalues at the outer vertices and
roundoff in the polynomial recurrences. The [joint refinement](BRESSLOFF_JOINT.md)
at 207 and 225 modes still misses the rate criterion. Bound the coupling
to the high-frequency complement, test wider spatial steps with the
refined aperture and vary preferred orientations independently.
To establish a complete roll connection, track
the three-wave product through a zero or a change of symmetry and test
the largest transverse rate at any candidate roll junction.

Work in parallel against the model-specific plans. Keep the existing preset
catalog and report commands as the interface. Use one regression test per
failure mode before implementation and verify regenerated JSON in isolation.

- [x] Compare visual-field masks at a common resolution. Test rings, orientation
  mapping, disjoint edges, missing targets and incompatible profiles.
- [x] Fit renderer parameters per panel, retaining baseline scores and the
  distinction between in-sample fit and independent evidence.
- [x] Check stability and conditional phase selection against the source.
- [x] Run Rule refinement, convergence and fit checks and the three driven
  diagnostics. See the corresponding implementation status and plan.
- [x] Regenerate reports, verify website hashes, check the browser and record
  unresolved scientific targets. Keep exploratory extensions separately labeled.

## Current results

- 24 named paper presets are exposed through the Rust registry, CLI, API, and
  browser viewer.
- `reports/paper-calibration.json` now uses
  `format: bressloff-paper-calibration-v4` with explicit
  `model_family = bressloff_orientation_hypercolumn` metadata.
- The default report has 17 preset passes and 7 review items. Three of
  five stability checks pass. Figures 16, 17, 37 and 39 have digitized
  comparisons. Figures 38 and 40 have schematic axes. The new positive
  exchange check flags Figure 38. Figure 40 still depends on an independent
  quintic sign estimate. See [stability](stability.md).
- All 16 [visual-field targets](../reports/figure-targets/README.md) have
  baseline and fitted scores. No panel passes all six thresholds.
- Separate results cover [Rule](RULE_2011_IMPLEMENTATION_STATUS.md),
  [driven fields](DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md) and
  [exploratory controls](EXTENSIONS.md).

The workstreams below preserve the original design and effort estimates.
Use the results above for current validation status.

The implementation deliberately separates three claims:

1. **Rendered target coverage**: the requested visual family can be generated.
2. **Branch-selection agreement**: the normalized amplitude/stability machinery
   selects the same family or phase variant as the source discussion.
3. **Figure-level reproduction**: the generated image or curve matches the
   paper figure geometry closely enough to support quantitative comparison.

## Workstream 1 - Digitized Figure Geometry Calibration

**What it reflects**

This work asks whether generated outputs match the paper figures as figures, not
only as named pattern families. It covers the non-contoured single-map figures
29/30 and the contoured double-map figures 31-36.

**Information quality**

- Strong: source figure identity, planform family, single-map versus double-map
  distinction, and even/odd parity.
- Medium: exact scale, phase, threshold, roll angle, rhombic angle, contour
  sampling density, and crop geometry.
- Weak: machine-readable reference data. The figures need manual or scripted
  digitization from the source pages; the papers do not provide numeric image
  masks.

**Concrete tasks**

1. Create a `reports/figure-targets/` convention for public-safe derived
   calibration data. Do not commit original figure scans unless reuse permission
   or a compatible license is confirmed.
   The v3 report includes baseline and fitted parameters.
2. Add a local/private extraction path for source-page screenshots and derived
   binary/edge masks.
   Status: first pass complete for Figures 29-36. Keep source PDFs, page
   renders, crops, private config, and derived source profiles under ignored
   `private/figure-targets/`; commit only generated report fields and
   public-safe documentation.
3. Add a calibration command mode that exports fixed-size rendered stills for
   each preset with stable viewport, scale, phase, and threshold settings.
   Implemented in `bressloff-geometry --fit-geometry`.
4. Add image metrics:
   - edge/contour overlap for contoured figures,
   - radial/angular profile error for rings, tunnels, and cobwebs,
   - active-fraction and edge-density residuals for scalar masks,
   - lattice-angle error from private source-angle annotations.
   Status: implemented as first-pass source-target diagnostics. Source angles
   currently use the same dominant angular-profile bin convention as the
   generated still metrics.
5. Add per-preset calibration fields:
   - target image/mask ID,
   - metric values,
   - accepted parameter set,
   - figure-level status.

**Acceptance criteria**

- Each Figure 29-36 preset has a reproducible still export.
- Each still has at least one quantitative comparison metric.
- The report distinguishes categorical pass from geometry-calibrated pass.
- Public docs can say which figures are calibrated without showing copyrighted
  figure crops.
- Calibration language stays disabled until every required metric passes the
  documented threshold gate and private crop/threshold/source-angle QA is
  explicitly reviewed.

The next review should test registration and mask thresholds independently
and assess angle measurements on synthetic patterns with known symmetries.
The 24-bin angular maximum cannot resolve the fitted 36-ray example.
Contoured panels also need a review of glyph placement and scale.

**Effort**

- Practical first pass: 2-4 focused days.
- Polished figure-by-figure calibration: 1-2 weeks.

## Workstream 2 - Source-Fitted Phase And Threshold Values

**What it reflects**

This work asks whether the renderer is drawing the same analytic variant as the
source tables and captions, especially for square/cobweb, `hex_pi`,
honeycomb/0-hexagonal, triangular, and non-contoured threshold figures.

**Information quality**

- Strong: source tables identify lattice families and even/odd branches.
- Medium: phase labels can be reconciled across the 2001 article, the 2002
  summary, and the 2012 review, but the sign conventions need careful checking.
- Medium-low: exact scalar thresholds for non-contoured regions are visual
  rather than directly tabulated.

**Concrete tasks**

1. Add explicit phase metadata to the registry:
   - `branch = roll|square|rhombic|hex_0|hex_pi|triangle|patchwork_quilt`,
   - `lattice = roll|square|rhombic|hexagonal`,
   - `phase_convention = source|renderer|review`.
2. Add renderer-level names for the 0-hexagonal and pi-hexagonal variants rather
   than treating `honeycomb` and `hex_pi` as informal aliases.
3. Add threshold controls to paper presets instead of relying only on global
   defaults.
4. Add a phase-sign audit against the source tables before changing branch
   selector signs.
5. Update calibration checks so phase mismatch and family mismatch are separate
   statuses.

**Acceptance criteria**

- `fig35_hex_even` and `fig5_hex_cortical` report a phase-specific status, not a
  generic hexagonal mismatch.
- Non-contoured Figure 29/30 presets declare their activity threshold and expose
  it in the report.
- The registry has enough explicit taxonomy fields to support Rule 2011 without
  overloading Bressloff-specific labels.

**Effort**

- 2-5 focused days.

## Workstream 3 - Stability Curve Digitization

**What it reflects**

This work asks whether the linear-stability and bifurcation machinery has the
right curve shapes and transition points, not only the right branch labels.

**Information quality**

- Strong: source anchors for Figures 16, 17, 37, 38, 39, and 40.
- Medium: curve shapes are visible in the papers, but exact numeric data is not
  distributed as tables.
- Medium-low: absolute biological threshold values remain tied to normalized
  choices in the current implementation.

**Concrete tasks**

1. Add curve export modes for:
   - even/odd marginal stability scans,
   - eigenfunction coefficient diagnostics,
   - even hexagonal bifurcation diagnostics,
   - odd hexagonal bifurcation diagnostics.
2. Digitize source curves into private calibration data, then commit only
   derived numeric targets when license-safe.
3. Add error metrics:
   - critical `q` error,
   - branch parity agreement,
   - curve-shape correlation,
   - branch-exchange point error.
4. Add `stability_reports[].curve_metrics` to the v4 report schema.
5. Keep normalized and source-fitted reports separate until the sigmoid
   operating point and absolute threshold scale are explicit.

**Acceptance criteria**

- Figures 16/17 have curve-level checks, not just parity checks.
- Figures 37-40 report coefficient/bifurcation curve metrics.
- The report states whether a failure is a normalization issue, a sign issue, or
  a missing higher-order term.

**Effort**

- 3-7 focused days for a useful curve-calibration pass.

## Workstream 4 - Higher-Order Odd-Hexagonal Branch Selection

**What it reflects**

This is the main remaining mathematical fidelity gap. The renderer can draw the
odd triangular branch, but the current normalized cubic selector still selects
the honeycomb/0-hexagonal partner for the odd-hexagonal stability target. The
source discussion says odd hexagonal stability depends on higher-order terms.

**Information quality**

- Strong: the source identifies the odd triangular, 0-hexagonal, roll, and
  patchwork-quilt branches as the relevant branch family.
- Medium: the qualitative stability ordering is available.
- Uncertain: the exact higher-order coefficients may require careful derivation
  from appendices/review formulas or additional source reconciliation.

**Concrete tasks**

1. Write a derivation note for the current cubic selector:
   - implemented terms,
   - normalized constants,
   - missing higher-order terms,
   - branch cases it can and cannot decide.
2. Extract the odd-hexagonal amplitude-equation terms needed for Figure 40.
3. Add a selector mode:
   - `selector = normalized_cubic`,
   - `selector = source_higher_order_odd_hex`.
4. Add tests that keep the current normalized behavior visible while allowing a
   source-fitted selector to pass the Figure 40 target.
5. Update `fig36_triangle_odd` and `fig40_odd_hex_bifurcation` to point to the
   source-fitted selector once validated.

**Acceptance criteria**

- `fig40_odd_hex_bifurcation` no longer fails because triangle selection is
  collapsed into honeycomb by the normalized cubic selector.
- The report names which selector produced each branch result.
- The old normalized selector remains available as a diagnostic, so the change
  is auditable.

**Effort**

- 4-10 focused days if the needed terms are straightforward to extract.
- Longer if the coefficients have to be rederived from multiple source
  sections.

## Workstream 5 - Patchwork Quilt Branch

**What it reflects**

Patchwork quilt is part of the odd-hexagonal branch taxonomy. It is mainly a
branch/stability validation target, not a central public visual-field preset in
the current page.

**Information quality**

- Medium-good for branch identity and source relevance.
- Medium-low for exact visual rendering as a public figure target.

**Concrete tasks**

1. Add `PatternPreset::PatchworkQuilt` only after the branch basis is explicit.
2. Add `fig36_patchwork_quilt_odd` or a non-rendering
   `patchwork_quilt_odd_branch` report entry, depending on whether it should be
   visual or diagnostic.
3. Tie the branch into the higher-order odd-hexagonal selector.
4. Document whether it is unstable, diagnostic-only, or visually useful under
   the source parameter regime.

**Acceptance criteria**

- The registry can represent patchwork quilt without mislabeling it as
  honeycomb, triangle, or generic hexagonal.
- The calibration report explains whether the branch is expected to render,
  remain unstable, or appear only as a bifurcation diagnostic.

**Effort**

- 1-3 days for a basic diagnostic branch.
- More if it is tied to full higher-order odd-hexagonal calibration.

## Workstream 6 - Registry And Cross-Model Generalization

**What it reflects**

The Bressloff registry should become the pattern for adding Rule 2011 and later
models without forcing every paper into Bressloff-specific terms.

**Information quality**

- Strong for engineering design. The current registry already centralizes
  Bressloff paper metadata.
- Medium for cross-model taxonomy. Rule uses a scalar E/I flicker model rather
  than Bressloff's orientation-hypercolumn model, so the shared fields need to
  be chosen carefully.

**Concrete tasks**

1. Split registry fields into:
   - source metadata,
   - model-family metadata,
   - render target metadata,
   - calibration status metadata.
2. Add `model_family`:
   - `bressloff_orientation_hypercolumn`,
   - future `rule_flicker_ei`.
3. Add `render_domain`:
   - `cortical`,
   - `visual_field`,
   - `stability_curve`,
   - `bifurcation_curve`.
4. Add a report schema note for the v4 transition.
   Status: complete; v4 is the current Bressloff report schema.
5. Keep Bressloff and Rule selectors separate, even if both feed a common
   retinocortical rendering stage.

**Acceptance criteria**

- Adding a Rule 2011 preset does not require changing Bressloff-specific
  calibration vocabulary.
- The viewer can list paper examples by source/model family.
- The report can compare Bressloff static planforms and Rule flicker-driven
  regimes without pretending they are the same model.

**Effort**

- 1-2 days for a clean v4 registry/report design.
- Additional work belongs to the Rule implementation itself.

## Recommended Sequence Before Rule

1. Keep the current Bressloff registry refactor as the base.
2. Add `model_family` and `render_domain` fields before adding Rule presets.
   Status: implemented in the v4 Bressloff report metadata.
3. Start Rule 2011 as a separate scalar E/I model path.
   Status: started as `model_family = rule_flicker_ei` with a separate Rule
   preset registry and qualitative regime report.
4. Return to Bressloff digitized calibration after Rule has a minimal working
   simulator and qualitative regime presets.
   The v3 geometry report covers all 16 panels. Independent checks of
   registration and orientation remain open.

This sequence keeps the project moving while avoiding a false sense that the
remaining Bressloff work is a blocker for Rule. The unresolved Bressloff items
are important, but they are refinement and calibration work rather than missing
source incorporation.
