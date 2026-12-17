# Bressloff V1 Form Constants Lab

The [latest Figure 38 results](docs/BRESSLOFF_FIGURE38_125.md) follow
a stationary pattern from 1.032% to 1.270173% above onset. A numerical
contraction test supports a continuous segment on a fixed grid, conditional
on the estimated bounds. Its connection to the figure at 10% remains open.

The [1.24 results](docs/BRESSLOFF_FIGURE38_124.md) check the growth of
shape perturbations, refine the long-wavelength damping estimates and
compare stationary fields at 459 and 495 sites per axis. At one fixed
shift the two tracked decay rates changed by 0.0363% and 0.0484%.
Both changes fall below 0.1% for this step. The remaining distance
to the continuum limit is unknown.

The [1.23 results](docs/BRESSLOFF_FIGURE38_123.md) identify
a growing shape perturbation at 10% above onset on the large-X arm.
On a different solution, they test long-wavelength damping on a third
grid and separate angular from spatial changes in two decay rates.

The [1.22 results](docs/BRESSLOFF_FIGURE38_122.md) trace
two shape modes through the hexagon junction, test damping across
a band of long wavelengths and refine the spatial grid to 459 sites.

The [1.21 results](docs/BRESSLOFF_FIGURE38_121.md) locate
the low-gain turn on the unequal branch, estimate the damping beyond
translations and test seven forecasts against a finer spatial grid.

The [1.20 results](docs/BRESSLOFF_FIGURE38_120.md) compare the
two slow rates at N423, check the coupled stability calculation
and track the branch from the hexagon.

The [1.19 results](docs/BRESSLOFF_FIGURE38_119.md) compare
two slow rates across spatial and angular refinements, test possible
branch connections and examine the remaining stability problem.

The [1.18 results](docs/BRESSLOFF_FIGURE38_118.md) test the
closest branch approach and separate changes in spatial resolution from
changes in the number of orientation channels.

The [1.17 results](docs/BRESSLOFF_FIGURE38_117.md) extend the
equal-gain comparisons and examine how restoring spatial frequencies
changes the stability calculation for a fixed field.

The [1.16 results](docs/BRESSLOFF_FIGURE38_116.md) compare the
two pattern families over every translation and lattice symmetry. They also
separate two weak decay rates and test how much the retained spatial band
changes the slower rate.

The [1.15 results](docs/BRESSLOFF_FIGURE38_115.md) identify a
growing perturbation on the roll-derived branch at 10% above onset. They
also compare the hexagon-side solutions on two grids at 96 orientations.

The [previous Figure 38 study](docs/BRESSLOFF_FIGURE38_114.md) follows two families
of patterns to the same gain. One connects to a hexagon. The other emerges
near a roll and retains a different phase at 10% above onset. Whether the
families meet elsewhere and whether the hexagon-side pattern is stable in
the continuum remain open. The [earlier studies](docs/BRESSLOFF_FIGURE38_FOLLOWUP.md)
explain how the two families were identified.

Open the [orientation simulator](viewer/orientation-gpu/index.html) locally,
or start with the [paper draft and evidence](manuscript/README.md).
The [bias study](docs/BRESSLOFF_SCALING.md) explains when the cubic
approximation predicts the measured crossing. The [aperture scan](docs/BRESSLOFF_APERTURE.md)
and [trajectories](docs/BRESSLOFF_APERTURE_RUNS.md) compare narrow and wide
lateral coupling. The [phase test](docs/BRESSLOFF_TRIAD.md) and
[spatial refinement](docs/BRESSLOFF_WIDER.md) test the limits of the
branch and stability results.

The [Figure 38 continuation](docs/BRESSLOFF_CONNECTION.md) traces the
corrected 10% pattern to a hexagon. The complete link to the roll
remains open. The [measured schematic](docs/BRESSLOFF_FIGURE38.md)
has no literal linear gain calibration. At the corrected field the
[finite-wave bounds](docs/BRESSLOFF_CLOSURE.md) and
[long-wave bounds](docs/BRESSLOFF_ANNULUS.md) now cover every
nonzero phase shift under explicit spectral and arithmetic assumptions.
See the [independent polynomial checks](docs/BRESSLOFF_GUARD.md)
and [joint refinement](docs/BRESSLOFF_JOINT.md) for what remains uncertain.
From 207 to 225 modes the field meets the 0.1% comparison target
while the decay rate changes by 0.11100% after angular refinement.

Start with the [Bressloff reproduction atlas](viewer/reproduction.html)
on the local server. Inspect what grows from noise, compare 16 generated
visual-field panels before and after alignment, and review the evidence
for each branch. The [classical reproduction report](docs/BRESSLOFF_REPRODUCTION.md)
separates the original papers, numerical checks and remaining discrepancies.
Open [Robustness](viewer/reproduction.html#robustness) to inspect slow
instabilities on [larger cells](docs/BRESSLOFF_MULTICELL.md), branch
connections, response offsets, sampling and periodic drive. The
[human comparison](viewer/reproduction.html#people) tests a
[fixed geometric prediction](docs/BRESSLOFF_CENTER.md) against two
archived image recreation methods.
The [complete repetition search](docs/BRESSLOFF_FIRST.md) and
[directional calculation](docs/BRESSLOFF_CURVATURE.md) locate the first
unstable repetitions and characterize the long waves that disrupt them.
The [Figure 38 endpoint test](docs/BRESSLOFF_ENDPOINT.md) found two solutions
at the same gain. [Following the turn](docs/BRESSLOFF_ARC.md) found a third.
The [refinement study](docs/BRESSLOFF_ARC_REFINEMENT.md) and
[reflection test](docs/BRESSLOFF_ARC_MIRROR.md) found five solutions
on 99 × 99 sites. All five have [growing disturbances](docs/BRESSLOFF_ARC_STABILITY.md).
The [99-site turn](docs/BRESSLOFF_ARC_TURN99.md) connects a different pair.
Those findings depend on how the nonlinear response is sampled. With
[denser sampling](docs/BRESSLOFF_OVERSAMPLE.md) at the same spatial cutoff,
all five starts reach one pattern. The [stability check](docs/BRESSLOFF_OVERSAMPLE_STABILITY.md)
finds two nearly neutral shifts and decay of the next mode. The spatial
limit remains open.
The [resolution study](docs/BRESSLOFF_BANDWIDTH.md) separates the
effects of spatial modes, response samples and orientation count.
The [one-cell growth rates](docs/BRESSLOFF_BANDWIDTH_STABILITY.md)
extend through 135 modes per side.
The [two-cell test](docs/BRESSLOFF_DOUBLE.md) allows a disturbance
to alternate along the first lattice direction at the earlier 99-mode cutoff.
The [larger-domain study](docs/BRESSLOFF_SECTORS.md) extends that test
to other directions and longer periods, with checks at 99, 135 and
171 spatial modes per side.
The [directional check](docs/BRESSLOFF_LONGWAVE.md) fills the 8 × 8 grid,
tests twelve directions at longer periods and predicts the slowest
long-wave decay near 26.45°. The [orientation check](docs/BRESSLOFF_ORIENTATION_STABILITY.md)
compares 48, 72 and 96 orientations. The [translation analysis](docs/BRESSLOFF_TRANSLATIONS.md)
explains why the apparent growth of a uniform shift vanishes with denser response sampling.
Open [Figures 34 & 38](viewer/reproduction.html#papers) to compare the
[two versions of Figure 34b](docs/BRESSLOFF_RETINAL.md) and see which
[patterns resist small disturbances](docs/BRESSLOFF_EXCHANGE.md).
The [larger domains view](viewer/reproduction.html#wide) compares spatial
frequencies and local directions with the [stability of repeated patterns](docs/BRESSLOFF_SIDEBANDS.md).

Use [Grid & period](viewer/reproduction.html#sensitivity) to compare the
same start at two resolutions. The [period study](docs/BRESSLOFF_PERIOD.md)
shows why a locally stable solution can be hard to reach from noise.
The [full-field comparison](docs/BRESSLOFF_ALIGNMENT.md) tests the new
40.9° solution. The [longer-period example](docs/BRESSLOFF_THIRD.md)
retains a substantial third wave through time 72,000.

Step through [transient squares](viewer/reproduction.html#transient) to see
two perpendicular waves give way to stripes. The [solver comparison](viewer/reproduction.html#solvers)
shows 26 matched Rust and Python experiments. Run the [updated Rust server](docs/BRESSLOFF_BRIDGE.md)
to try new seeds and gains with the same centered field.

Open [the temporal comparison](viewer/temporal.html) on the local server
to explore why the coupled sheet loses patterns at 11 Hz. The
[analysis and reproduction guide](docs/TEMPORAL.md) covers the constant-input
control, two questionnaire datasets, human EEG and the 219-setting drive study.
Select **Weak feedback · exploratory** for the setting with improved frequency
rankings. Both predicted peak frequencies still differ from the observed peaks.

Open [the paired field laboratory](viewer/field.html) on the local server
to compare two live sheets, inspect the 12-frequency sweep and browse 16
generated planforms. The [coupled model report](docs/COUPLED_LAB.md)
explains the controlled comparison, limitations and reproducibility checks.
The [NeuralField inventory](docs/NEURALFIELD_INVENTORY.md) distinguishes
the different versions of Rule's browser demonstrations.

The [independent checks](docs/INDEPENDENT_CHECKS.md) compare published figures,
generated fields and human ratings. The [2026 research update](docs/FLICKER_RESEARCH_2026.md)
includes an analysis of both Hewitt image-recreation experiments.
With the server running, open
[`/viewer/validation.html`](viewer/validation.html) to explore the results.
For Michael Rule’s separate interactive demo, use the
[direct GPU simulator link](https://michaelerule.github.io/neuralfield/gpu/wilson_cowan/wilson_cowan_gpu_v12c_zero_boundary_region_partly_sanitized_for_teaching.html).
Choose **A · Beautiful Chaos** to run that preset. **Stop** pauses and **Step**
advances the simulation. The public link opens a fresh session in each browser.

Interactive visualizations for the geometric hallucination model described by
Bressloff, Cowan, Golubitsky, Thomas, and Wiener. The lab focuses on making the
model's cortical planforms, retino-cortical mapping, orientation contours, and
linear-stability / branch-selection machinery inspectable in a browser.

This repository is a public, MIT-licensed derivative of
[`karacsm/V1-sim`](https://github.com/karacsm/V1-sim), which implemented a
notebook simulation of V1 activity and retino-cortical visualization. The Rust
viewer added here is meant for fast parameter exploration and paper-figure
calibration, not for claiming a calibrated flicker-frequency prediction.

See the [source and experiment review](docs/SOURCE_COVERAGE_REVIEW.md)
for the studies behind each model, gaps in coverage and related software.
The [report guide](reports/README.md) explains how to rerun the comparisons.

## What It Shows

- Retino-cortical mapping from cortical activity to visual-field coordinates.
- Neural-field dynamics based on equation 2.1 from Bressloff et al.
- Direct analytic planforms for rings, rays, spirals, cobweb/square, rhombic,
  honeycomb, pi-hexagonal, and triangular hexagonal branches.
- Orientation contour overlays using the Bressloff double-map relation
  `phi_R = phi + theta_R`.
- Kernel controls for local and lateral interaction widths and inhibition.
- Linear stability scan over dimensionless wavenumber `q`, including even/odd
  branch readout.
- Cubic amplitude-equation branch readout for roll, square/cobweb, rhombic, and
  hexagonal families.
- First-class paper-oriented presets for the figure 16/17 stability examples,
  the figure 29/30 single-map non-contoured examples, the figure 31-36
  double-map contoured planform families including roll subpanels, and the 2002
  figure 5-7 convenience examples.
- Optional orientation-channel export payloads for planform or dynamics runs.
- JSON calibration reports that compare each named preset's expected target with
  the rendered planform, same-lattice branch readout, and source metadata.
- A separate Rule-Stoffregen-Ermentrout 2011 scalar E/I flicker generator with
  qualitative high-frequency stripe and low-frequency hexagonal presets.
- A separate driven-input neural-field registry plus generated MacKay,
  Bolelli, and Nicks diagnostics. These stay distinct from both the Bressloff
  orientation-hypercolumn and Rule flicker model families.

## What It Does Not Claim

- It is not a calibrated simulator of specific strobe or flicker frequencies.
- It does not reproduce an entire psychedelic or altered state.
- It does not make therapeutic, clinical, or safety claims.
- It should not be used as a substitute for participant-report or empirical
  reconstruction tools.

The honest use is exploratory: tune the model, compare it with the paper's
descriptions, and make the mathematical claim visually checkable.

## Quick Start

The [validation guide](reports/README.md) lists the report checks. See
[stability diagnostics](docs/stability.md) for branch selection,
[Rule diagnostics](docs/RULE_2011_IMPLEMENTATION_STATUS.md) for forcing and
Floquet comparisons, [driven fields](docs/DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md)
and [paired examples](docs/EXTENSIONS.md) for the other model families.

Requirements:

- Rust toolchain with Cargo.
- A modern browser.
- Python is optional for the viewer. Report regeneration, source extraction
  and independent numerical checks use Python. See the [report guide](reports/README.md).

Build the fast Rust viewer:

```powershell
cargo build --manifest-path rust-v1-sim\Cargo.toml --release
```

Serve the interactive viewer:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe serve --port 8892 --host 127.0.0.1 --root .
```

Open:

```text
http://127.0.0.1:8892/viewer/index.html
```

Use **Save frame** to retain up to four display snapshots in this browser.
[Compare](viewer/experiments.html) opens the saved frames alongside generated
reference runs, numerical measurements and paired controls. **Export run**
downloads the full simulator payload, including parameters and random seed.
**Export comparison** downloads the selected pair. Serve the viewer over HTTP
so it can read report files. Dynamics runs include a compact two-byte axial
orientation and selectivity pair per cell and frame for the contour overlay.

The long-form generated-model walkthrough lives at:

```text
http://127.0.0.1:8892/viewer/deep-dive.html
```

Export a static payload:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe export --generator planform --pattern cobweb --n 96 --m 24 --frames 120 --t 18 --out viewer\frames.json
```

Export one named paper preset with the full orientation-channel tensor:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe export --paper-preset fig31_square_even --export-orientations --out reports\fig31-square-even.json
```

Generate a side-by-side JSON calibration report for the named paper presets:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe calibrate --out reports\paper-calibration.json
```

Generate public-safe Bressloff figure-geometry still targets for Figures 29-36:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe bressloff-geometry --fit-geometry --out reports\figure-targets\bressloff-generated-stills.json
```

Run the full local verification wrapper:

```powershell
powershell -ExecutionPolicy Bypass -File tools\verify.ps1
```

The wrapper runs Rust formatting, tests, clippy, website JavaScript syntax
checks, `git diff --check` in both repos, and the report-to-website asset hash
comparison listed in `AGENTS.md`.

Generate the first Rule 2011 qualitative regime report:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-report --out reports\rule-2011-regimes.json
```

Generate the first simulator-backed Rule frequency/amplitude sweep report:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --out reports\rule-2011-sweep.json
```

Generate the denser website/analysis map:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-sweep --preset-grid dense --out reports\rule-2011-sweep-dense.json
```

Generate the first dedicated Rule Floquet calibration surface:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe rule-floquet --out reports\rule-2011-floquet.json --curve-refine-steps 64 --curve-refine-tolerance 0.000001 --validation
```

Use `--mode-min`, `--mode-max`, and `--mode-steps` to refine the Figure
8-style wave-number scan. The default mode grid covers 0.5-4.0 cycles and is
dense enough to expose first-pass +1 and -1 sign-change crossings. The report
also refines beta-axis crossings into source-axis `boundary_curves` for Figure
8-style wave-number versus forcing-period calibration. The default
`rule_fig8_source_like` parameter set names the current source-like constants
from the paper extraction; explicit CLI flags still override individual values.
The Figure 8 source beta normalization is now an explicit zero-offset model
decision: `source_beta = 0.42868451880191133 * model_beta_cycles` by default.
Use `--figure8-beta-scale` to change that domain scale, or use
`--source-beta-modes` / `--source-beta-min` / `--source-beta-max` /
`--source-beta-steps` to specify the scan on the source Figure 8 beta axis.

Check the 61-period Figure 8C comparison and parameter search.

```powershell
python tools/regenerate.py rule-2011-figure8 rule-2011-fit-search
python tools/rule_refinement.py
```

The [fixed-drive comparison](reports/rule-2011-figure8.json) checks
periodic closure and meets the diagnostic thresholds on four branches.
The [refinement study](docs/RULE_2011_IMPLEMENTATION_STATUS.md) checks
numerical sensitivity. The source-axis scale still needs independent validation.
The search keeps `rule_fig8_source_like` unchanged and checks single and paired
calibration trials against the digitized Figure 8C source curves. The objective
uses the configured domain-normalized beta residual while preserving raw,
scale-only, and affine beta-axis mappings as diagnostics.

Generate the public-safe driven neural-field example registry:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe driven-registry --out reports\driven-neural-fields-registry.json
```

Generate the first MacKay localized-input diagnostic report:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe mackay-report --out reports\mackay-localized-input.json --n 112 --iterations 48
```

The MacKay report contains generated fields, numeric diagnostics, and validation
flags only. It is a first-pass diagnostic, not a source-figure reproduction
claim.

Generate the first Bolelli-Prandi localized time-periodic input diagnostic:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe bolelli-report --out reports\bolelli-time-periodic-input.json
```

The Bolelli report contains generated 1D profiles, period residuals, response
phase, stripe-width diagnostics, an equation-derived principal-pole width
comparison, source-equation Figure 5 principal-pole curve samples, and a
generated phase-derived width in the same pole convention when the fit passes
the public diagnostic gate. It is a source-target diagnostic, not a calibrated
source-figure reproduction claim; generated half-max support is kept as an
auxiliary renderer metric. True source-panel digitization is only needed if the
project later chooses plot-image comparison; the current layer is
source-equation comparison.

Generate the first Nicks orthogonal-response amplitude diagnostic:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe nicks-report --out reports\nicks-orthogonal-response.json
```

The Nicks report contains generated cortical/log-polar frames, wavevector
detuning metrics, orthogonality error, amplitude-equation residuals, and an
equation-derived 2:1 wavevector target comparison. It now also records
Appendix-B kernel-derived coefficient diagnostics, a source-equation Figure
8 boundary curve, a public residual field over the source grid, a
source-derived Figure 8 acceptance policy, residual thresholds, and
parameter-grid region checks. It is a source-target diagnostic, not a calibrated
source-figure reproduction claim.

Check all reference outputs with the release build and the local targets
described in [figure targets](reports/figure-targets/README.md).

```powershell
python tools/regenerate.py
```

The checker regenerates files in a temporary directory, compares SHA-256
hashes and allows only small floating-point roundoff. Add `--update` to
replace changed reports after all selected runs succeed. Source images,
binary masks and numeric target profiles stay under the ignored `private/` tree.

## Viewer Workflow

Use `Generator -> Planform` for direct Bressloff-style pattern families. This is
the fastest way to inspect the retino-cortical map and contour overlays.

Use `Pattern -> Auto branch` to let the current linear-stability scan and branch
selector choose a rendered planform family. The `Stability` controls set the
`q` scan range and resolution. The `Kernel` controls expose the local and
lateral interaction parameters, including the lateral angular spread `theta0`
used by Bressloff's widened lateral-connection example.

Use `Generator -> Dynamics` to run the neural-field solver path. Warmup trimming
is enabled by default for playback so the low-contrast onset transient does not
consume half the animation.

Use `Generator -> Rule flicker E/I` for the Rule, Stoffregen, and Ermentrout
2011 scalar E/I model family. Rule presets are separate from the Bressloff paper
preset list and start with qualitative seeded regimes: high-frequency
period-doubled stripes and low-frequency one-to-one hexagons. These reuse the
viewer and retinocortical display surface, but not Bressloff orientation
contour glyphs or amplitude-equation branch selection.

Use `Bressloff preset` to load a named Bressloff figure starting point. The catalog
currently covers 24 targets: figure 16/17 stability cases, figure 29/30
non-contoured single-map planforms, figure 31-36 contoured double-map planforms
including roll subpanels, and 2002 figure 5-7 aliases. Use `Planform mode ->
Non-contoured` for scalar activity-threshold images where contour orientation is
not part of the paper target. The calibration readout reports whether the
current parity, contour mode, rendered planform, and branch selector agree with
the preset's expected target. Enable `Export orientation channels` only when you
need the heavier `[frame,row,col,orientation]` payload for downstream analysis.

## Project Layout

```text
rust-v1-sim/          Rust server, payload generator, and model implementation
  src/models/         Bressloff, Rule, and driven-field model-family modules
  src/numeric/        Shared numeric helpers for convolution and metrics
viewer/               Browser viewer, controls, and model notes
docs/                 Public implementation roadmaps and future work plans
tools/                Report regeneration, source extraction, checks and legacy helpers
v1_model.py           Python model code retained from the exploratory path
v1_frames.py          Python payload exporter retained for comparison
V1-sim.ipynb          Upstream notebook lineage from karacsm/V1-sim
```

## Model Notes

- [`viewer/BRESSLOFF_MODEL_NOTES.md`](viewer/BRESSLOFF_MODEL_NOTES.md) tracks
  the implemented formulas, normalizations, and remaining fidelity targets.
- [`viewer/BRESSLOFF_FIDELITY.md`](viewer/BRESSLOFF_FIDELITY.md) is the current
  fidelity checklist.
- [`viewer/PAPER_FIGURE_COMPARISON.md`](viewer/PAPER_FIGURE_COMPARISON.md)
  tracks the named paper figure presets and public comparison rules.
- [`docs/BRESSLOFF_FUTURE_IMPLEMENTATION_PLAN.md`](docs/BRESSLOFF_FUTURE_IMPLEMENTATION_PLAN.md)
  turns the remaining Bressloff calibration gaps into concrete implementation
  workstreams.
- [`docs/RULE_2011_IMPLEMENTATION_STATUS.md`](docs/RULE_2011_IMPLEMENTATION_STATUS.md)
  tracks the separate Rule flicker E/I implementation and deferred Floquet/sweep
  work.
- [`docs/DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md`](docs/DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md)
  audits the post-Rule driven-input neural-field papers and turns them into a
  public-safe implementation plan for localized input, time-periodic input,
  MacKay/Billock-Tsou-style targets, and deferred architecture/color extensions.
- [`docs/ORIGINAL_AUTHOR_SOFTWARE_METHODS.md`](docs/ORIGINAL_AUTHOR_SOFTWARE_METHODS.md)
  records what the source papers say about original software stacks and
  numerical workflows. It is implementation provenance, not a claim that this
  repo has the authors' code or exact figure scripts.
- [`docs/BIFURCATIONKIT_REFERENCE_AUDIT.md`](docs/BIFURCATIONKIT_REFERENCE_AUDIT.md)
  audits the local ignored BifurcationKit.jl reference clone and identifies
  which continuation, Newton-Krylov, Floquet, and sidecar ideas are useful for
  future Rule, pinwheel, and color-field work.
- [`docs/WEB_HOSTING_PLAN.md`](docs/WEB_HOSTING_PLAN.md) describes the
  server-backed container deployment path for a public interactive version.
- [`viewer/README.md`](viewer/README.md) documents the local browser viewer.
- [`viewer/deep-dive.html`](viewer/deep-dive.html) is the public, notebook-style
  Bressloff and Rule modeling article backed by the same generated animations as
  the interactive lab.

## Public Article

A public explanation with Bressloff-rendered animation exports is available at:

<https://mesmerprism.com/projects/bressloff-v1-form-constants.html>

Related work such as Brain Candy can use this repository as a model reference,
but this repository is not a Brain Candy codebase. Its direct purpose is to make
Bressloff's V1 form-constant model interactive and inspectable.

## Sources

- Bressloff, P. C., J. D. Cowan, M. Golubitsky, P. J. Thomas, and M. C.
  Wiener. "Geometric Visual Hallucinations, Euclidean Symmetry and the
  Functional Architecture of Striate Cortex." *Philosophical Transactions of
  the Royal Society B* 356, no. 1407 (2001): 299-330.
  <https://doi.org/10.1098/rstb.2000.0769>
- Bressloff, P. C., J. D. Cowan, M. Golubitsky, P. J. Thomas, and M. C. Wiener.
  "What Geometric Visual Hallucinations Tell Us About the Visual Cortex."
  *Neural Computation* 14, no. 3 (2002): 473-491.
  <https://doi.org/10.1162/089976602317250861>
  Public PDF mirror: <https://gwern.net/doc/psychology/vision/2002-bressloff.pdf>
- Bressloff, P. C. "Spatiotemporal Dynamics of Continuum Neural Fields."
  *Journal of Physics A: Mathematical and Theoretical* 45, no. 3 (2012):
  033001. <https://doi.org/10.1088/1751-8113/45/3/033001>
  Note: search indexes an old Utah PDF path for this review, but direct requests
  currently return 404, so the DOI/IOP landing page is the stable public link.
- Ermentrout, G. B., and J. D. Cowan. "A Mathematical Theory of Visual
  Hallucination Patterns." *Biological Cybernetics* 34 (1979): 137-150.
  <https://doi.org/10.1007/BF00336965>
- Rule, M., M. Stoffregen, and B. Ermentrout. "A Model for the Origin and
  Properties of Flicker-Induced Geometric Phosphenes." *PLOS Computational
  Biology* 7, no. 9 (2011). <https://doi.org/10.1371/journal.pcbi.1002158>
- Amaya, I. A., N. Behrens, D. J. Schwartzman, T. Hewitt, and T. T. Schmidt.
  "Effect of Frequency and Rhythmicity on Flicker Light-Induced Hallucinatory
  Phenomena." *PLOS ONE* 18, no. 4 (2023).
  <https://doi.org/10.1371/journal.pone.0284271>
- Hewitt, T., I. Amaya, R. Beaute, A. K. Seth, T. T. Schmidt, and D. J.
  Schwartzman. "Stroboscopically Induced Visual Hallucinations: Historical,
  Phenomenological, and Neurobiological Perspectives." *Neuroscience of
  Consciousness* (2025). <https://doi.org/10.1093/nc/niaf020>
- Hewitt, T., E. J. Grove, A. Seth, and D. J. Schwartzman. "Image Recreation
  Methods Enable Quantitative Characterization of Geometric Visual
  Hallucinations." PsyArXiv preprint (2026).
  <https://doi.org/10.31234/osf.io/2gtsy_v1>
  Interactive visualization: <https://imagerecreationdataviz.netlify.app/>
- CountYourCulture. "Form Constants and the Visual Cortex."
  <https://isomerdesign.com/countyourculture/2011/03/13/form-constants-visual-cortex/>
- CountYourCulture. "Form Constant Visualization - Type I."
  <https://isomerdesign.com/countyourculture/2011/03/16/form-constant-visualization-type-1/>
- Qualia Research Institute. "Oscilleditor Reference Manual."
  <https://qri.org/oscilleditor/doc/reference-manual>
- karacsm. "V1-sim." GitHub repository.
  <https://github.com/karacsm/V1-sim>

## License And Attribution

MIT licensed. See [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).

The original `V1-sim` notebook and baseline project were created by Márton
Karácsony and released under the MIT License. This repository retains that
license and attribution. Additions in the Rust viewer, browser UI, and
Bressloff fidelity notes are also distributed under MIT.
