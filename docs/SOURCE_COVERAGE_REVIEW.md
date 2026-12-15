# Source and experiment coverage

See the [coupled field study](COUPLED_LAB.md) for updated model comparisons,
the [software inventory](NEURALFIELD_INVENTORY.md) for the author demos,
and the [continuation report](RULE_CONTINUATION.md) for new instability maps.

Reviewed 12 December 2026

**Follow-up results.** The tables below record the starting inventory.
See the [independent checks](INDEPENDENT_CHECKS.md) for subsequent experiments,
their measured outcomes and the issues that remain unresolved.
The [2026 flicker update](FLICKER_RESEARCH_2026.md) adds peer-reviewed
records, preprint versions and the two Hewitt recreation datasets.

**The core model papers are represented. Experiment coverage is incomplete.**
The strongest quantitative result is the [dense Rule Figure 8C comparison](../reports/rule-2011-figure8.json).
It passes all seven diagnostic checks against four digitized branches. The
strongest counterexample is [Nicks Figure 10](../reports/nicks-orthogonal-response.json).
Every localized simulation decays where the paper reports persistent stripes.
Both results are informative about the implementations. Predicting what
people see requires independent observations and a model of how cortical
activity relates to those observations.

This review covers the experiments relevant to the [Bressloff plan](BRESSLOFF_FUTURE_IMPLEMENTATION_PLAN.md),
[Rule mapping](RULE_2011_FIGURE_MAPPING.md) and [driven-field plan](DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md).
I checked the reports and model definitions against figure captions,
equations, author publication lists, software repositories and data records.
Web searches combined author names with visual hallucination, V1, spatial
forcing, flicker, MacKay, Billock–Tsou, continuation, software and dataset
terms. This was a targeted search. It cannot establish exhaustive coverage,
and I did not execute external code or reanalyse participant data.

## What the evidence supports

The [driven registry](../reports/driven-neural-fields-registry.json) currently
counts eight implemented examples and one partial example across three source
papers. Its zero future entries describe that inventory only. The [four
exploratory pairs](../reports/exploratory-fields.json) are separate. A
registered example may check an equation or one slice of a figure. The
tables below distinguish those checks from comparisons with published
coordinates and from experiments still missing.

### Spontaneous patterns and orientation

| Source and experiment | Evidence in this project | Missing test |
|---|---|---|
| [Ermentrout and Cowan, 1979](https://pubmed.ncbi.nlm.nih.gov/486593/) | Foundational scalar pattern theory cited in the [README](../README.md). | A useful baseline would compare selected wave numbers and scalar retinal maps before adding orientation tuning. The diffuse Rule drive answers a different question. |
| [Bressloff et al., 2001](https://doi.org/10.1098/rstb.2000.0769), Figs. 16–18 and 37–40 | [Stability results](stability.md) compare numeric curves for 16a, 17, 37 and 39. The 38 and 40 branch checks remain under review. | Sweep inhibition against both critical wave numbers in 16b. Check the bulk instability in 18 separately. Compare the coefficient scale as well as the shape in 37 and 39. Treat 38 and 40 as schematic. |
| Same paper, Figs. 19–36 | [Geometry report](../reports/figure-targets/README.md) compares all 16 visual-field panels in 29–36. None passes all six tests. | Pair cortical panels 19–26 with 29–36 in order. Fit cortical geometry first, freeze its parameters, then test the inverse map and orientation transport. This separates planform, projection and glyph errors. |
| [Bressloff et al., Nonlinearity 2001](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf), Table 21 | A separate conditional selector explores odd hexagon versus triangle. The experimental quilt is a two-active-mode example. | Establish the quintic sign independently. Selecting the sign that produces the requested triangle would reuse the answer as input. |
| [Bressloff et al., 2002](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf), Figs. 4–7 | [Registry](../viewer/PAPER_FIGURE_COMPARISON.md) contains four cortical aliases, a representative visual-field alias and a lattice tunnel. | Run all four combinations of operating mode and critical wave number in 4. Check each 5→6 pair with the same settings. Exclude the numerical feathering the authors flag in 6b. Use 7b as the simulation target. |
| [Bressloff, 2012](https://doi.org/10.1088/1751-8113/45/3/033001), Figs. 28–33 | Review of spectra, orientation modes, bifurcation and maps. | Use these figures to cross-check conventions. Repeated examples in a review do not provide independent validation. |

Two additions would test the assumptions behind the disputed branches.
[Golubitsky, Shiau and Török](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/40988.pdf)
investigate weak anisotropy and rotating solutions. Compare branch changes
under a controlled anisotropy sweep before interpreting an animated phase
offset as a rotating solution. [Bressloff and Cowan’s crystal model](https://www.sciencedirect.com/science/article/abs/pii/S0167278902006772)
and [Bressloff’s Bloch-wave analysis](https://pubmed.ncbi.nlm.nih.gov/12190501/)
connect periodic feature maps to the onset spectrum. They supply a bridge
between the homogeneous hypercolumn model and the pinwheel example.

### Diffuse flicker

[Rule, Stoffregen and Ermentrout, 2011](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1002158)
test several distinct numerical models. A frequency sweep alone cannot
cover all of them.

| Original experiment | Current evidence and next measurement |
|---|---|
| [Fig. 1](https://doi.org/10.1371/journal.pcbi.1002158.g001) and [Fig. 2](https://doi.org/10.1371/journal.pcbi.1002158.g002) | Generic inverse mapping and 1D probes exist. Record the full space–time arrays at the source periods. Measure phase reversal after one period and recovery after two. |
| [Fig. 3](https://doi.org/10.1371/journal.pcbi.1002158.g003) and [Fig. 6](https://doi.org/10.1371/journal.pcbi.1002158.g006) | The first is a **1D** phase diagram. The second uses the 2D system. [Reduced probes](../reports/rule-2011-floquet.json) and a [2D sweep](../reports/rule-2011-sweep-dense.json) exist. Compare each dimension separately with the paper's time-averaged spatial contrast, averaging window and instability boundaries. |
| [Fig. 4](https://doi.org/10.1371/journal.pcbi.1002158.g004) and [Fig. 5](https://doi.org/10.1371/journal.pcbi.1002158.g005) | Fig. 4 tests 2D multistability under different initial conditions. The [seed comparison](RULE_2011_IMPLEMENTATION_STATUS.md#figure-4-seed-comparison) finds both axial directions but no dominant diagonal at 55 or 60 ms. For Fig. 5 compare phase-resolved frames and spatial shifts against [the regime examples](../reports/rule-2011-regimes.json). |
| [Fig. 7](https://doi.org/10.1371/journal.pcbi.1002158.g007) | Missing distinct four-variable reduction. Reconstruct the traces, pattern depth and stable and unstable periodic branches. The spatial E/I sweep cannot validate this reduction. |
| [Fig. 8](https://doi.org/10.1371/journal.pcbi.1002158.g008) | A/B have sampled multiplier checks at 60 and 110 ms. At amplitude 0.6 with no inhibitory drive, [dense C](../reports/rule-2011-figure8.json) matches four branches with normalized RMS 0.05776 and continuity 0.933. The coarse scan matches three. [Refinement](RULE_2011_IMPLEMENTATION_STATUS.md) checks numerical stability. Independently justify the beta scale and test D by continuing zero-margin tangencies across amplitudes. Keep D out of the fit. |
| [Fig. 9](https://doi.org/10.1371/journal.pcbi.1002158.g009), [Fig. 10](https://doi.org/10.1371/journal.pcbi.1002158.g010) and [Fig. 11](https://doi.org/10.1371/journal.pcbi.1002158.g011) | The [validation section](../reports/rule-2011-floquet.json) includes inhibition slices, an illustrative normal form and paired hemifields. Remaining checks are measured boundary displacement, model-derived coefficients and phase locking across coupling conditions and seeds. |

### Localized and structured input

| Source | Current evidence | Missing experiment or ambiguity |
|---|---|---|
| [MacKay, 1957](https://www.nature.com/articles/1801145c0) and [Billock and Tsou, 2007](https://pubmed.ncbi.nlm.nih.gov/17470794/) | The simulations address complementary rings and rays. | Separate afterimages from simultaneous bias. For Billock–Tsou Fig. 3, score all four combinations of central or peripheral placement and fan or circle input. Measure response location, orientation, feature count and movement independently. Apparent motion in Fig. 4 is another condition. |
| [Tamekue, Prandi and Chitour, 2024](https://arxiv.org/pdf/2311.07338), Figs. 4–9 | [MacKay report](../reports/mackay-localized-input.json) contains two linear examples and a converged Gaussian-only control. | Add unperturbed gratings alongside localized inputs, compare zero contours, and test the saturating response in 7–8 against 5–6. Compare finite boundary effects before drawing conclusions about inhibition. Fig. 9 concerns the analytic roots. |
| [Tamekue, Prandi and Chitour, localized stimuli](https://www.aimsciences.org/article/doi/10.3934/dcdsb.2024135), Figs. 8–13 and Table 1 | Missing dedicated comparison. This study directly addresses the same Billock–Tsou target with a stationary additive model. | Test the odd-response control, sweep clipping asymmetry and slope, and run the four tabulated left/right conditions. Measure energy orthogonal to the input on the unforced side. Preserve this as a separate model alongside Nicks. |
| [Bolelli and Prandi, 2025](https://link.springer.com/article/10.1007/s10851-025-01257-7), Figs. 2–6 | [Periodic report](../reports/bolelli-time-periodic-input.json) includes linear locking, three principal-pole families and phase-derived widths at five angular frequencies. | Check the retinal direction of travel, compare static and flickering MacKay inputs and verify all three width curves independently. Angular frequency λ gives period 2π/λ in model time. |
| Same paper, Figs. 7–8 | The linear periodic example does not exercise the nonlinear center/surround experiment. | Check one period after convergence in cortical and retinal coordinates. Test both transfer functions below and keep the linear control. |
| [Nicks et al., 2021](https://doi.org/10.1137/20M1366885), Figs. 1–9 | [Nicks report](../reports/nicks-orthogonal-response.json) includes maps, four 1D resonance orders and the Fig. 8 reduced grid. Fifteen global field runs remain finite at ordinary scale and five show large growth. | Separate existence in Figs. 3–5 from stability and branch changes in 6–7. Continue the 1D branches with adaptation in 9. Equation-derived boundaries in 8 share model assumptions. |
| [Nicks Fig. 10 and Appendix C](https://research.vu.nl/ws/files/153185550/Understanding_sensory_induced_hallucinations_From_neural_fields_to_amplitude_equations.pdf) | The two stationary and two traveling targets all decay in the implemented half-space field. The [energy estimate](DRIVEN_NEURAL_FIELDS_IMPLEMENTATION_PLAN.md) explains decay under the chosen normalization. | Check gain, DC balance, forcing amplitude and frequency conventions first. Then compare grid/time refinement and the supplement's motion. A stationary response needs sustained transverse energy. A traveling response also needs a measured phase velocity. |

**Two source checks matter for Bolelli.** In [Eq. 88 and Fig. 5](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig5)
the denominator is interpreted as `sqrt(2) × π`. Using `sqrt(2π)` enlarges
the widths by a factor of √π. At λ = 100 the corrected pole calculation
gives about 0.56 and 2.81 for the first two pairs, consistent with the
plotted endpoints. For the listed third pair it gives about 1.12, while
the green curve appears near 0.84. This is a visual scale check with
limited precision. Retain the listed pair until the plotted values can be
verified against independent numerical data.

The [Fig. 8 caption and Remark 4.6](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig8)
give different transfer functions. The caption clips `s` to [−1.5, 3].
The surrounding text clips `3s` to [−1.5, 1]. The two have different
small-signal gains and saturation levels. The article's data availability
statement offers supporting data through the authors.

### Architecture and adjacent perception

The [extension guide](EXTENSIONS.md) defines four useful paired controls.
Each leaves a distinct experiment open.

| Paper | Current control | Original target still open |
|---|---|---|
| [Veltz, Chossat and Faugeras](https://doi.org/10.1186/s13408-015-0023-8) | Square pinwheel winding versus parallel bands | Compare square and hexagonal maps under long-range coupling, including dynamics on the perturbed torus. |
| [Faugeras, Song and Veltz](https://www.numdam.org/articles/10.5802/crmath.289/) | Opponent color versus achromatic field | Implement the analytic planforms of Figs. 2–5 and their retinal maps before testing the continuation diagrams and localized states in 8–12. |
| [Carroll and Bressloff](https://epubs.siam.org/doi/10.1137/16M1076125) | Gradient versus tangent overlay | Test whether the phase arises dynamically under polarity reversal and laminar coupling. |
| [Sarti and Citti](https://arxiv.org/pdf/1406.0289) | Directional versus distance-only affinity | Compare the connectivity kernel and the eigenvalue spectrum, then recover two groups using distinct eigenvectors as in Figs. 8–10. |

## Position among related tools and datasets

The project's useful contribution is connecting a named source experiment to
its Rust parameters, generated field, numerical checks and browser view.
The [upstream V1 notebook](https://github.com/karacsm/V1-sim) supplies the
implementation lineage. [Michael Rule's neuralfield](https://github.com/michaelerule/neuralfield)
offers interactive WebGL neural-field demonstrations. [Prandi's software
list](https://dprn.github.io/) links the [MacKay notebook](https://github.com/dprn/MacKay)
and [Billock–Tsou notebook](https://github.com/dprn/MacKay-Billock_Tsou-2022).
Those repositories identify earlier companion papers. Compare matched
inputs, kernel conventions and output statistics before claiming agreement
with later articles. [BifurcationKit](https://github.com/bifurcationkit/BifurcationKit.jl)
provides a separate route to continuation and stability tests. The
[software ledger](ORIGINAL_AUTHOR_SOFTWARE_METHODS.md) records original
methods, with current implementation status in the reports above.

Three independent comparisons would make the model more informative.

1. **Frequency and geometry.** [Amaya et al.](https://doi.org/10.1371/journal.pone.0284271)
   link [questionnaire data](https://osf.io/5d29g/) for frequency and
   rhythmicity. Test periodic versus temporally irregular model input at
   matched mean drive. The [Hewitt et al. preprint](https://www.trevorhewitt.com/projects/research-paper-image-recreations-of-visual-hallucinations)
   already appears in the README. Compare aggregate geometry by frequency.
   The [Grove et al. preprint](https://www.biorxiv.org/content/10.64898/2026.02.18.705710v1)
   analyses 10,598 drawings and can expose missing pattern classes. Its
   [visualization](https://ejgrove.github.io/dreamachine_visualization/)
   expressly restricts separate reproduction of drawings.
2. **Motion.** [Pearson et al.](https://doi.org/10.7554/eLife.17072)
   constrained the percept to an annulus and measured motion, eccentricity
   and adaptation. Test cortical speed across annulus radii with a fixed
   projection. This provides a measurable challenge for dynamic models.
3. **Competing mechanisms.** [Gulbinaite et al.](https://pubmed.ncbi.nlm.nih.gov/39255789/)
   fit bounded wave solutions to mouse V1 recordings. Their [Dryad data](https://doi.org/10.5061/dryad.vdncjsz42)
   enable a comparison of spatial peak spacing and temporal resonance against
   the periodic field. Keep mouse cortical physiology separate from human
   perceptual reports. [Hewitt et al.'s review](https://doi.org/10.1093/nc/niaf020)
   discusses this distinction and conflicting predictions about spatial scale.

## Recommended order

First resolve the Bolelli scale and transfer-function discrepancies and the
Nicks decay result. These affect interpretation even with a converged solver.
Next freeze the Bressloff cortical fits and Rule beta scale before testing
retinal panels and Figure 8D. Then use the localized-input controls and
independent datasets to compare mechanisms. Record source version, panel,
input, domain, observable, control, expected behavior, uncertainty and
whether the data were used in fitting for every new experiment. This keeps
future coverage counts auditable.
