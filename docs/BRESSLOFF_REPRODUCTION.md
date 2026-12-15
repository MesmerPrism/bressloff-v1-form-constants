# Reproducing Bressloff's V1 form constants

**Research snapshot 1.6 · 12 December 2026**

**Source package 1.12 · 13 December 2026**

The [draft paper](../manuscript/README.md) treats the distinction between
a zero crossing and stabilization. [Lower response bias](BRESSLOFF_SCALING.md)
brings the predicted and measured crossing gains closer. The [phase study](BRESSLOFF_TRIAD.md)
finds no neutral phase direction at the sampled unequal states after
removing translations. The [wider grids](BRESSLOFF_WIDER.md) compare
18-mode and 36-mode increments. See the [angular operator check](BRESSLOFF_CROSSCHECK.md),
[aperture scan](BRESSLOFF_APERTURE.md), [finite-time runs](BRESSLOFF_APERTURE_RUNS.md)
and [interactive lab](../viewer/orientation-gpu/index.html) for the other experiments.

**Figure 38 update · 13 December 2026 · Source package 1.11**

The [joint refinement](BRESSLOFF_JOINT.md) corrects the stationary
fields at 207 and 225 modes with 1,930 and 2,101 aperture nodes.
The same disturbance decays on both grids. Its rate changes by
0.11100%, above the 0.1% benchmark even with the conditional residual
allowances. The field changes by 0.02285%. The high-frequency estimate
limits possible sources of growth in the continuous aperture model.
Coupling between low and high frequencies remains unresolved.

**Branch and stability · Source package 1.10**

The [corrected branch](BRESSLOFF_CONNECTION.md) reaches a zero-phase
hexagon at about 0.07097% above onset after turning near 0.06405%.
The two continuation paths at 6% agree to within 3.38 × 10⁻¹³ in
relative field norm. The sampled roll-side family has the opposite
three-wave product and still has a growing mode at the roll junction.
The entire bridge marked RA in the schematic remains unconfirmed.

At 10% above onset the [finite-wave estimate](BRESSLOFF_CLOSURE.md)
and [translation calculation](BRESSLOFF_ANNULUS.md) now give negative
linear growth for every nonzero phase shift under the stated assumptions.
Only translations are neutral at zero. The [polynomial controls](BRESSLOFF_GUARD.md)
test the shifted complement gaps. The leading eigenvalue bounds on the
outer mesh remain assumptions. This result is for the finite 99-mode
model. The [continuum study](BRESSLOFF_CONTINUUM.md) tests the sensitivity
of a weak rate and explains why aperture sampling must also be refined.

**Earlier comparison · Source package 1.9**

The [measured diagram](BRESSLOFF_FIGURE38.md) places the marked
hexagon loss about 1.017 times as far from onset as the marked roll
transition. A cubic roll that stabilizes requires a ratio greater
than three. Figure 38 is useful as a schematic. Reading transition
gains from its horizontal distances would misrepresent the equations.
The corrected 10% field is dominated by two waves, with a weaker
third wave. The continuation above resolves the hexagon end numerically.

The [finite-wave calculation](BRESSLOFF_GAPS.md) bounds part of the
space between sampled disturbances under explicit spectral assumptions.
The [five-grid test](BRESSLOFF_SPATIAL_RATES.md) confirms the sign of
the weakest predicted long-wave rate. Its magnitude still changes
by 0.185% on the finest pair. The [translation analysis](BRESSLOFF_NEUTRALITY.md)
separates exact symmetry from the effect of spatial sampling.
An independent [polynomial test](BRESSLOFF_FILTER.md) probes the gap
between translations and the remaining one-cell spectrum.

**Earlier coverage · Source package 1.8**

The [directional study](BRESSLOFF_LONGWAVE.md) found decay in every
additional 8 × 8 sector and twelve directions each at 32 and 128 cells
per side, at both 99 and 135 modes per axis. The slowest predicted
long-wave direction lies near 26.45°. A direct test there confirmed
decay on both grids. [Increasing orientation count](BRESSLOFF_ORIENTATION_STABILITY.md)
preserved decay in three selected tests. The [translation analysis](BRESSLOFF_TRANSLATIONS.md)
traces apparent growth of uniform shifts at low response sampling to aliasing.

**Earlier coverage · Source package 1.7**

In the [larger-domain tests](BRESSLOFF_SECTORS.md) all 64 leading
rates were negative. The two-, three- and four-cell repetitions
were checked in every additional direction at 99 and 135 modes per
side. Five directions were tested at 8, 32 and 128 cells per side.
At 171 modes we repeated the two- and 128-cell checks. Decay gets
very slow for long waves. Other directions on large domains and
the continuum limit remain open.

**Figure 38 update · 13 December 2026 · Source package 1.6.6**

On a [two-cell strip](BRESSLOFF_DOUBLE.md) the leading disturbance
that alternates along the first lattice direction decays at a rate of
0.001864 per model time unit. We used the corrected 99-mode field.
This tests one extra period and direction. Other periods, directions
and the behavior on finer grids remain open.

**Figure 38 update · 13 December 2026 · Source package 1.6.5**

The [spatial and angular resolution check](BRESSLOFF_BANDWIDTH.md)
extended the corrected pattern to 171 spatial modes per side. The
field changed by 0.044% from 153 to 171 and 0.083% from 135 to 171.
Both pass the 0.1% criterion. The wider step from 117 to 153 missed
it. All tested orientation changes stayed below 0.001%. On [one
periodic cell](BRESSLOFF_BANDWIDTH_STABILITY.md), the first mode after
the two shifts still decayed at 135. Larger domains and continuum
stability remain open.

**Figure 38 update · 13 December 2026 · Source package 1.6.4**

With [denser sampling of the nonlinear response](BRESSLOFF_OVERSAMPLE.md),
five different starting solutions at 10% above onset settle on one pattern
after correction and translation. We could step below the earlier turn.
At the finest response sampling, [two shifts have rates too small to
resolve](BRESSLOFF_OVERSAMPLE_STABILITY.md) and the next mode decays.
The answer still changes when we retain more spatial frequencies.
These results qualify the earlier one-cell branch and stability findings.

Source package 1.6.3 added [spatial refinement](BRESSLOFF_ARC_REFINEMENT.md)
and [reflection](BRESSLOFF_ARC_MIRROR.md) tests. On 99 × 99 sites we
found five distinct fields at 10% above onset. All five have
[growing disturbances](BRESSLOFF_ARC_STABILITY.md). The [99-site turn](BRESSLOFF_ARC_TURN99.md)
connects the restart to the corrected reflection. These results apply to
sampled fields on one cell. The continuum limit remains open.

Source package 1.6.2 followed the [Figure 38 endpoint test](BRESSLOFF_ENDPOINT.md)
through a [turn in gain](BRESSLOFF_ARC.md). We found three distinct stationary
solutions at 10% above onset on 81 sites. Continuing from 6% gives
X/Y = 0.012935. Refining the grid at fixed gain gives 0.020208, the value
shown in the original atlas. Following this second state back through the
turn gives 0.021227. All three have distinct counterparts on 85 sites.
The [grid checks](BRESSLOFF_ARC_GRID.md) leave the spatial limit open.
The interactive atlas remains at 1.6. In the updated archive, open
**Bressloff-reproduction-1.12.html** for the same interactive views.

Small random perturbations give rise to organized patterns above the predicted instability. Which patterns persist depends on the available wavelengths, the gain and the response function. In the eight primary angular runs on one square cell, a single set of stripes wins. On tripling the square side, all four angular runs develop two strong wave directions by time 12,000.

In a running checkout open [/viewer/reproduction.html](/viewer/reproduction.html). Start in *Robustness* for the limits of the stability results and *Human images* for the new geometric test. *Figures 34 & 38* explains the discrepancy between editions. The original illustrations are in the [2001 article](https://doi.org/10.1098/rstb.2000.0769) and the [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf). The [Rust guide](BRESSLOFF_BRIDGE.md) explains how to run new experiments.

## What changed in 1.6

* **First unstable sizes.** The [complete search](BRESSLOFF_FIRST.md) covers 340,536 nonzero Fourier sectors, counting conjugates and repeated fractions, for two unequal solutions on 13 × 13 sites with 24 orientations. For X/Y = 0.25 the first growing sectors occur at 91 × 91 copies. For X/Y = 0.50 they occur at 63 × 63 copies. The two directions are ±30° in each case. The four sign changes persist with 19 × 19 sites and 48 orientations. Growth is extremely slow at the boundary.
* **Which direction grows fastest?** In the [long-wave limit](BRESSLOFF_CURVATURE.md) the two peak directions differ from the finite-size result. They lie at ±31.30° and ±34.44° respectively. The second pattern is vulnerable across a much wider angular range.
* **Roll stability.** [Two further disturbances](BRESSLOFF_ROLL_LIMIT.md) begin growing around 1.147% and 6.046% above onset. The leading transverse rate is already positive there. An apparent stabilization much farther from onset changes dramatically with the angular grid. The contoured roll still lacks a reproducible stability exchange under the specified response.
* **Positive unequal waves.** The [extended calculations](BRESSLOFF_BEYOND.md) reach 15% above onset on three grids. They do not establish another roll or hexagon junction. At 10% above onset the small-wave projection varies strongly with spatial sampling. A small projection alone cannot demonstrate that the entire spatial wave has disappeared.

## What changed in 1.5

* **Selection from noise.** A [five-period experiment](BRESSLOFF_BASIN.md) gives 42 pairs at 60°, 12 at 40.89° and six mixed states across 60 starts at 6,000 time units. At 95% of the original period, ten of twelve select 40.89°. None do at the original period. Twelve more starts double angular resolution and twelve change the periodic boundary identification.
* **Figure 38.** The [signed continuation](BRESSLOFF_CONTINUATION.md) finds a roll meeting for the negative triad while another disturbance still grows. The positive branch folds near X/Y = 0.680. The scalar branch passes through the equal hexagon twice. Changing the [response offset](BRESSLOFF_BIAS.md) changes the stable shapes even within one cell.
* **Stability across cells.** Both tested unequal solutions have a [slow growing disturbance](BRESSLOFF_MULTICELL.md) on 96 × 96 repetitions. In one direction the sign changes between 90 and 91 repeats for X/Y = 0.25, and between 62 and 63 for X/Y = 0.5. Other directions could change earlier.
* **Implementation.** In the [Dynamics sampling test](BRESSLOFF_ANGULAR.md), increasing the orientation count changes the angular self-coupling omitted by the original solver. In two coarse grids with 24 orientations, the first instability lies at the sampling limit. Checking all modes lowers the estimated onset gain from 4.305 to 4.059 on the 24 × 24 grid and from 4.915 to 4.783 on the 32 × 32 grid. The original Dynamics and spectral models use different gain scales. All defaults remain in place.
* **Periodic input.** Adding [uniform periodic input](BRESSLOFF_PERIODIC.md) separately recovers the unforced trajectories at zero input. With centered tanh and the wrapped kernel, input can lower critical-mode growth. At fixed uniform response amplitude the predicted growth rate is independent of period. This mechanism alone cannot account for frequency tuning.
* **Human images.** In an [exploratory secondary analysis](BRESSLOFF_CENTER.md) of [Hewitt and colleagues’ data](https://osf.io/md4bs/), the fixed models and both recreation methods favor a common center. The model advantage (+0.182) exceeds both human averages (+0.099 and +0.134). The effect also occurs in the 80 Hz comparison images. The result supports a geometric prediction while leaving its perceptual origin unresolved.

## What survives a stricter test

* **Length and resolution.** The [period comparison](BRESSLOFF_PERIOD.md) repeats the 120° experiments on two grids. A 5% shorter period changes which waves prevail in all four starts, even though the original two-wave solution remains locally stable in the tested spectra. In the [single square cell](BRESSLOFF_EPISODE_GRID.md), the same 24 of 96 starts passed through a temporary square in each of four settings. Individual durations changed by up to 140 time units.

* **Transient squares.** In [288 trajectories](BRESSLOFF_TRANSIENTS.md), we followed 32 seeds in three fields at each of three gains. At +1.2% excess gain, 24 of 96 trajectories passed through a square-like state. Every one ended as a roll. The count falls to 13 with a stricter balance threshold. A transient explanation is plausible under these conditions. The study cannot assign probabilities to human experiences.
* **Two-wave states.** At time 12,000 the four larger 120° fields matched a [stationary solution](BRESSLOFF_MATCH.md) within 0.069–0.373% relative error after rotation and translation. This comparison uses every channel, with no amplitude adjustment. A small grid-dependent difference persists.
* **Agreement between solvers.** The new [spectral implementation](BRESSLOFF_BRIDGE.md) in Rust reproduces the reference field over 26 matched trials. The largest relative difference is below 8.5 × 10⁻¹³. Four separate tests of the older Dynamics integrator using its own connectivity also pass. The original viewer defaults remain unchanged.
* **Full-field follow-up.** The [40.9° stationary solution](BRESSLOFF_ALIGNMENT.md) matches all four shorter-domain fields within 0.026% on the finer grid at time 36,000. In the [longer domain](BRESSLOFF_THIRD.md), odd seed 11 retains a third wave with 18.14% of spatial power through time 72,000. It comes within 0.106% of a stationary shape after translation. Very slow positional drift remains possible.
* **Figure 34b.** The [two versions](BRESSLOFF_RETINAL.md) differ by an average of 44.995° at 894 matched stroke locations. The author manuscript agrees with the odd cortical example. The journal illustration has even geometry. The [manuscript fit](BRESSLOFF_EDITIONS.md) passes all six checks. This additional fit leaves the journal benchmark unchanged.
* **Figure 38.** With the specified shifted logistic response we find different outcomes for scalar and contoured fields. See the [roll calculation](BRESSLOFF_EXCHANGE.md), [hexagon calculation](BRESSLOFF_HEXAGON.md) and [unequal-wave solutions](BRESSLOFF_RECTANGLE.md). The schematic lacks a unique numerical operating point.

## What the evidence supports

| Question | Result | Scope |
|---|---|---|
| Can we locate the transition to pattern formation? | All 36 primary above-threshold trials grew and all 36 below-threshold trials decayed. | Three fields on three small periodic cells, four seeds each. |
| Do the patterns match the illustrated solutions? | 20 rolls, 8 rhombi and 8 mixed outcomes at the primary end time. | The paper illustrates possible solutions, including unstable ones. |
| Is the rendered geometry accurate? | Mean foreground overlap was 0.301 with fixed conventions and 0.905 after registration. Five of 16 fitted images met all six criteria. | Fitting uses the same retinal targets as scoring. |
| Does the Rust simulator agree with its own linearization? | All 12 probes reproduced the predicted growth sign. The largest absolute rate error was below 1.32 × 10⁻⁷. | The discrete threshold changes substantially with resolution. |
| Is the whole model calibrated? | No. The [frozen preset checks](../reports/paper-calibration.json) remain at 17/24 and the stability checks at 3/5. | The original stills clear all six criteria on 0/16 panels. New diagnostics do not replace these baselines. |

The tests concern mathematical models. They provide no direct evidence for how often a person perceives a given form. The Rule flicker model, driven fields and experimental data have separate validation questions.

## Reconstructing the equations

The [source concordance](BRESSLOFF_SOURCE_CONCORDANCE.md) maps the 2001 figures, the [symmetry analysis](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf) and the [2002 model](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf) to specific tests. A search of the publications, author listings, ModelDB and public repositories did not locate verified original figure-generation code. This is an independent reconstruction.

The [spectral field](../tools/bressloff_emergence.py) evolves du/dt = −u + μ K S(u). Its centered response is tanh(u), with a sensitivity test using tanh(u)/(1 − b tanh(u)). For the orientation fields we normalize by the first angular harmonic, use 20° and 60° local widths, and compare wrapped and finite-interval kernels. The lateral excitation and inhibition have widths 1 and 3, equal weight, and a half-line factor of 0.2 after normalization. Zero angular spread favors the odd branch. A 60° half-width favors the even branch. The scalar case reduces the operator to its orientation average. These are explicit modeling choices. The [convention checks](../reports/bressloff-concordance.json) also examine the constant angular term in the even perturbation expansion.

At each spatial wavenumber we find the largest eigenvalue of K. Its maximum gives the critical wavenumber q and its reciprocal gives the critical gain μc with unit decay and response slope. The [harmonic calculation](BRESSLOFF_SELECTION.md) gives an independent angular discretization check.

| Field | Critical q | Critical μ |
|---|---:|---:|
| Scalar | 0.9963 | 0.90850 |
| Odd, wrapped | 1.0504 | 0.89237 |
| Odd, finite | 1.0458 | 0.89230 |
| Even, wrapped | 1.0058 | 0.90499 |
| Even, finite | 1.0036 | 0.90490 |

## What grows from noise

The [204 simulations](../reports/bressloff-emergence.json) span 78 conditions. The initial field is Gaussian noise with standard deviation 10⁻⁴ and seeds 11, 23, 37 and 53 for the primary comparisons. No pattern is injected. The periodic cells deliberately admit waves at the critical frequency. Their reciprocal axes meet at 90°, 45° or 120°. The last choice admits a third wave of the same length. These constraints test competition between directions and limit any claim of independent wavelength selection.

The primary grid has 9 × 9 sites with 24 orientation samples for angular fields. Explicit midpoint steps of one model time unit run to time 400 below onset and 1,800 above it. At ±1.2% around onset the early logarithmic amplitude rates over the first 32 units agree with ±0.012 to within 3 × 10⁻⁷. Final spatial RMS lies between 0.1278 and 0.1599 above and below 2.51 × 10⁻⁷ in the decay controls.

| Field | 90° cell | 45° cell | 120° cell |
|---|---|---|---|
| Scalar | 4 rolls | 4 rolls | 4 rolls |
| Odd | 4 rolls | 4 rhombi | 4 mixed |
| Even | 4 rolls | 4 rhombi | 4 mixed |

A roll has a second amplitude at most 15% of the largest. Balanced patterns require every expected amplitude to reach at least 80% of the largest. Other combinations are mixed. Spatial RMS below 0.001 is unresolved. When the expected modes capture less than 80% of nonuniform power we flag other modes. These descriptive cutoffs were chosen in this study.

Halving the step, increasing the spatial grid to 13 × 13 and doubling angular resolution gave zero changes of family in 18, 18 and 12 paired tests respectively. Absolute changes in final RMS stayed below 0.000027. Using finite angular kernels and detuning wavenumber by ±5% also preserved the paired labels. Response asymmetry matters. All four biased scalar trials on the 120° cell produced hexagons, with opposite phase choices for opposite signs of b.

**Larger domains preserve approximate spacing while allowing more directions.** In the [tripled cells](BRESSLOFF_DOMAINS.md), the original modes captured 6–53% of power across six square runs. Five dominant waves shifted to neighboring frequencies. A ±10% band around the predicted wavenumber captured 92.7–98.2% of power. At ±5% this drops to 6.4–53.1% because the neighboring frequencies lie just outside the band. Four new 120° runs retained 96.3–98.7% in the original modes. All ten fields were still evolving at time 1,800.

At [time 12,000](BRESSLOFF_DOMAINS.md#what-remains-at-time-12000) the two scalar squares approach rolls, while the angular squares put at least 47% of power into each of two direction bins. On the four tripled 120° cells, two leading amplitudes come within 0.02% of the single-cell stationary amplitudes, and the third falls below 0.5% of the strongest. Each condition has just two seeds.

### Why the mixed outcomes matter

In [20 longer trials](../reports/bressloff-late.json) we extended the 120° angular fields to time 12,000. All 12 centered runs developed two leading waves within 1% of each other and a third below 1% of the largest. We kept the original mixed labels for the earlier observations.

The [stationary calculation](BRESSLOFF_TWOMODE.md) checks 34 solutions and locates four changes in stability. At a fractional gain excess of 10⁻⁶ the missing wave grows, as the cubic theory predicts. At 1.2% excess the leading shape rates are −0.000488 for odd and −0.002007 for even. The missing wave decays. Shifting the origin and refining the grid separate small translation effects from this change. This explains how two-wave patterns can persist at finite gain. The even calculation uses a centered response with zero quadratic term.

The [longer-period calculation](BRESSLOFF_SIDEBANDS.md) finds decay for every additional sector on 2 × 2 through 8 × 8 repeats at 1.2% excess. Five sampled sectors also decay on each of four larger sizes through 96 × 96. Six direct nonlinear probes confirm the short-period rates. The longest disturbances decay very slowly. A general infinite-domain stability result remains open.

## Figure comparisons and discrepancies

The [registration study](BRESSLOFF_REGISTRATION.md) gives the six individual tests, the [earlier transfer study](BRESSLOFF_HOLDOUT.md) explains how cortical information predicts retinal geometry, and the [branch analysis](BRESSLOFF_SELECTION.md) examines stability. The pairs below list a then b. Dice is twice the common foreground area divided by the combined foreground areas. A value of one means exact overlap. The six checks separately evaluate radial and angular profiles, coverage, edge density, lattice angle and edge overlap.

| Cortical → retinal | Fixed Dice | Fitted Dice | Interpretation |
|---|---|---|---|
| 19 → 29 | 0.412 / 0.476 | 0.951 / 0.964 | Scalar square and roll. The coarse angle metric cannot resolve 36 repeats in 29b. |
| 20 → 30 | 0.631 / 0.162 | 0.926 / 0.955 | Scalar rhombus and hexagon. Both retain edge failures. |
| 21 → 31 | 0.183 / 0.196 | 0.962 / 0.869 | Even square passes after fitting. The roll is dynamically favored on the square cell. |
| 22 → 32 | 0.007 / 0.109 | 0.962 / 0.920 | Odd square passes after fitting. Its sensitivity to phase is particularly large. |
| 23 → 33 | 0.439 / 0.573 | 0.938 / 0.935 | Even rhombus misses the angle criterion. The fitted roll passes. |
| 24 → 34 | 0.418 / 0.271 | 0.937 / 0.319 | Odd rhombus misses angle. The roll has an unresolved direction discrepancy. |
| 25 → 35 | 0.434 / 0.226 | 0.960 / 0.966 | The fitted even π pattern passes. The favored phase depends on the quadratic response. |
| 26 → 36 | 0.106 / 0.173 | 0.949 / 0.964 | The fitted odd zero hexagon passes. The triangle has a different collective phase. |

The fixed arm transfers parameters using familiar figures. The fitted arm estimates alignment and rendering parameters from the retinal targets. Neither arm constitutes a blind validation. The earlier fitted Rust images averaged 0.536 Dice. On 34b, rotating only the strokes by 45° raises fitted overlap from 0.319 to 0.936. We retained the odd convention because the rotation conflicts with the cortical example. The comparison alone cannot establish why the two illustrations differ.

* **Figures 37 and 39.** The third-harmonic signs agree. A local spectral gap inferred from 37 near 0.1 gives RMS error 0.0000444 on 39. This describes the coefficient scale without uniquely identifying the kernel.
* **Figure 38.** The tested contoured profiles yield a negative cubic gap from Equation 54. At logistic bias 0.01 the scalar roll gains stability near 0.03794% above onset and the scalar hexagon loses it near 0.22330%. The finite-interval contoured hexagon loses stability near 0.07097%. The contoured roll still has a growing disturbance at the sampled gains. With one wave at a quarter of the other two amplitudes we find a solution with decaying shape disturbances at a gain where both the regular hexagon and the roll are unstable. These are one-cell calculations.
* **Figure 40.** The [source caption](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf#page=66) allows either triangles or hexagons depending on higher orders. The frozen preset asks for a triangle. The tested centered response favors the zero hexagon in the near-onset phase calculation. A unique triangle prediction would require further assumptions.

## The Rust simulator

The [finite stencil study](../reports/bressloff-stencil.json) uses the viewer's actual spatial offsets, angular bins, logistic response and RK4 step. The [probe](../rust-v1-sim/src/models/bressloff/stencil.rs) starts near the spatially uniform equilibrium, which can vary across angular bins. The [independent calculation](../tools/bressloff_stencil.py) Fourier transforms the exported weights, follows the equilibrium and refines the first detected crossing. Each probe measures the predicted Fourier component with a left eigenvector over 250 steps of 0.08. This measures early growth even when another frequency is more visible.

At 12 angles the critical gains for widths 24, 32, 48 and 64 were 5.345, 5.486, 5.151 and 4.599. At width 48, using 8, 16 and 24 angles gave 4.966, 5.666 and 4.962. For the first three widths with 12 angles, we tested two seeds at 5% below and above each threshold. The 12 matching rate signs support the implementation on those grids. The variation in the threshold prevents a claim of grid independence. These gain values use different kernel and response conventions from the spectral experiment.

## Reproduction instructions

The standalone HTML includes generated fields, images and metrics. It needs no server or installation. In the extracted directory, check the file manifest with `python tools/bressloff_release.py --verify`. The archive contains the classical reports and the Rust source crate. The other project pages and original publications are external resources.

The numerical checks here ran with Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0 and Pillow 12.1.1. Install PyMuPDF for article processing and use a Rust toolchain with Cargo for the viewer tests. Run these PowerShell commands from the repository root or extracted directory. The long integrations can take several minutes. Compare numerical tolerances across platforms, where floating-point output can differ.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m unittest discover -s tools
cargo test --locked --manifest-path rust-v1-sim/Cargo.toml
python tools/bressloff_concordance.py --out "$env:TEMP/bressloff-concordance.json"
python tools/bressloff_selection.py --out "$env:TEMP/bressloff-selection.json"
python tools/bressloff_emergence.py --out "$env:TEMP/bressloff-emergence.json"
python tools/bressloff_late.py --out "$env:TEMP/bressloff-late.json"
python tools/bressloff_twomode.py --out "$env:TEMP/bressloff-twomode.json"
python tools/bressloff_domains.py --out "$env:TEMP/bressloff-domains.json"
python tools/bressloff_relaxation.py --reference "$env:TEMP/bressloff-domains.json" --out "$env:TEMP/bressloff-relaxation.json"
python tools/bressloff_sidebands.py --out "$env:TEMP/bressloff-sidebands.json"
python tools/bressloff_transients.py --out "$env:TEMP/bressloff-transients.json"
python tools/bressloff_match.py --reference "$env:TEMP/bressloff-relaxation.json" --out "$env:TEMP/bressloff-match.json"
python tools/bressloff_episode_grid.py --out "$env:TEMP/bressloff-episode-grid.json"
python tools/bressloff_period.py --reference "$env:TEMP/bressloff-match.json" --out "$env:TEMP/bressloff-period.json"
python tools/bressloff_detuning.py --out "$env:TEMP/bressloff-detuning.json"
python tools/bressloff_oblique.py --out "$env:TEMP/bressloff-oblique.json"
python tools/bressloff_competition.py --reference "$env:TEMP/bressloff-period.json" --out "$env:TEMP/bressloff-competition.json"
python tools/bressloff_alignment.py --jobs 3 --out "$env:TEMP/bressloff-alignment.json"
python tools/bressloff_third.py --reference "$env:TEMP/bressloff-competition.json" --out "$env:TEMP/bressloff-third.json"
python tools/bressloff_exchange.py --out "$env:TEMP/bressloff-exchange.json"
python tools/bressloff_hexagon.py --out "$env:TEMP/bressloff-hexagon.json"
python tools/bressloff_rectangle.py --out "$env:TEMP/bressloff-rectangle.json"
python tools/bressloff_basin.py --jobs 4 --out "$env:TEMP/bressloff-basin.json"
python tools/bressloff_multicell.py --out "$env:TEMP/bressloff-multicell.json"
python tools/bressloff_bias.py --out "$env:TEMP/bressloff-bias.json"
python tools/bressloff_continuation.py --out "$env:TEMP/bressloff-continuation.json"
python tools/bressloff_beyond.py --out "$env:TEMP/bressloff-beyond.json"
python tools/bressloff_endpoint.py --jobs 2 --out "$env:TEMP/bressloff-endpoint.json"
python tools/bressloff_roll_limit.py --out "$env:TEMP/bressloff-roll-limit.json"
python tools/bressloff_curvature.py --out "$env:TEMP/bressloff-curvature.json"
python tools/bressloff_first.py --out "$env:TEMP/bressloff-first.json"
python tools/bressloff_periodic.py --out "$env:TEMP/bressloff-periodic.json"
python tools/bressloff_center.py --prediction "$env:TEMP/center-prediction.json"
cargo build --locked --release --manifest-path rust-v1-sim/Cargo.toml --target-dir "$env:TEMP/bressloff-compare-target"
python tools/bressloff_bridge.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-bridge.json"
python tools/bressloff_sampling.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-sampling.json"
python tools/bressloff_angular.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-angular.json"
python tools/bressloff_stencil.py --exe "$env:TEMP/bressloff-compare-target/release/bressloff-v1.exe" --out "$env:TEMP/bressloff-stencil.json"
Get-FileHash "$env:TEMP/bressloff-emergence.json", "reports/bressloff-emergence.json"
python tools/bressloff_release.py --out "$env:TEMP/atlas"
```

The selection calculation skips the optional comparison with digitized coefficients when local targets are absent. Recomputing retinal scores requires separate access to the authorized paper and the local inputs described in [Registration](BRESSLOFF_REGISTRATION.md). With these present, run `python tools/bressloff_registration.py --output "$env:TEMP/bressloff-registration.json"`. Source images, target masks and private extractions are excluded. The export command packages the reports in the repository. Temporary calculations leave those reports unchanged.

Regenerating the [edition measurements](BRESSLOFF_RETINAL.md) and [mask comparisons](BRESSLOFF_EDITIONS.md) requires authorized copies of both PDFs. Use `python tools/bressloff_retinal.py --out "$env:TEMP/bressloff-retinal.json"` and `python tools/bressloff_editions.py --out "$env:TEMP/bressloff-editions.json"` with the documented cache layout. Offline inspection and unit tests need neither file.

Recomputing the human intervals requires the separate archives listed in the [image comparison](BRESSLOFF_CENTER.md). The prediction command above needs only the supplied model masks.

## Remaining uncertainty

The first instability is located for equal repetition counts on one grid. The long-term nonlinear outcome, arbitrary aspect ratios and open boundaries remain unresolved. The positive contoured branch becomes sensitive to spatial resolution at larger gains. A distant connection remains possible. The archived reports cannot distinguish the influence of a centered interface from the geometry of the percept. An independent comparison would need controls for image creation and competing centered models. Connecting the periodic calculation to physical frequencies would require a separately constrained time scale and additional dynamics.
