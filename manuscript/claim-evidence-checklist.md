# Paper I claim and evidence checklist

Working review, 17 December 2026. Each row refers to a particular calculation. Keep its assumptions with its numbers when revising the paper. The [literature review](novelty-review.md) records the source equations, nearby prior work and author questions.

**Notation.** e = μ/μc − 1 denotes fractional excess gain. A value of 0.0002491251 means 0.02491251% above onset. Λ denotes the source amplitude-equation control variable. d denotes twice the cross overlap minus the self overlap, with any stated response and feedback corrections. Growth rates have the sign convention that positive means unstable.

## Current scope

Paper I makes claims A–E. The full-field branch, larger-domain and retinal
comparisons F–J below are background only. The previous draft included a
selection of them in the main text. The present draft instead derives the
unequal solution in the cubic equations and reports a separate numerical
check of the roll calculation.

| Added check | Evidence and scope |
|---|---|
| Signed branch | At positive η the unequal real triad (X,Y,Y) has X = η/d and e = aX² + (2a+d)Y². Its product has the sign of d. For negative d the phase-sum rate −η(Y²/X + 2X) is positive. See the [substitution test](../tools/test_bressloff_roll_replication.py). This calculation excludes zero and equal magnitudes before taking endpoint limits. |
| Separate implementation | The [dense check](../tools/bressloff_roll_replication.py) locates the same crossing directions on the 17-site cells, using the same wave numbers and different quadrature, stationary and spectral calculations. All 15 relative differences in excess were below 1.01 × 10⁻⁷ on the recorded host. An external replication remains outstanding. |
| Subsequent work outside Paper I | The [1.24 comparison](../docs/BRESSLOFF_FIGURE38_124.md) resolves two successive-grid changes below 0.1% at one shift. The [1.25 segment](../docs/BRESSLOFF_FIGURE38_125.md) passes a conditional contraction test on four intervals from 1.032% to 1.270173% above onset. Neither supplies a global branch or continuum proof. |

## Other numerical checks

- [Threshold scaling](../docs/BRESSLOFF_SCALING.md) compares 30 crossings.
  At b = 0.000625 the finite measured threshold reaches 98.1% of its cubic
  counterpart. The larger transverse rate still grows.
- [Aperture](../docs/BRESSLOFF_APERTURE.md) separates equal peak heights at
  different q from full angular degeneracy. [Nonlinear runs](../docs/BRESSLOFF_APERTURE_RUNS.md)
  give a fixed-time spatial comparison on 9, 13 and 17 sites.
- [Odd phase modes](../docs/BRESSLOFF_TRIAD.md) test a local route between
  branches after removing translations. A finite list of nonzero rates
  cannot exclude an intervening bifurcation.
- [Spatial refinement](../docs/BRESSLOFF_WIDER.md) separates changes over
  18 and 36 modes. Neither provides an error bound at infinite resolution.

## Main claims

| Claim and status | Check against the evidence | Limit on the conclusion |
|---|---|---|
| A. Conditional algebra | [Source manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf) Eqs. 6.3, 6.9 and 6.14, [derivation](novelty-review.md) and [independent angular solution](../docs/BRESSLOFF_SELECTION.md). With u₃⁺ > 0, d = −βu₃⁺ + O(β²). The larger roll rate is positive for d < 0 and R > 0. | Applies in the cubic truncation for sufficiently small positive β with a separated critical sector. A sign inference can survive a normalization change while the reported magnitudes change. |
| B. Independent overlap check | [Selection data](../reports/bressloff-selection.json) for the illustrative finite kernel give q ≈ 1.00360, d ≈ −0.007196 and the wrapped control gives d ≈ −0.006118 with unit fundamental. The positive square gap and negative odd hexagonal gap serve as sign controls. | Local and lateral illustration parameters were combined by assumption. Keep the angular kernel, eigenvector normalization and coupling convention with the result. See the [source concordance](../docs/BRESSLOFF_SOURCE_CONCORDANCE.md). |
| C. Finite-bias check | [Coefficient calculation](../docs/BRESSLOFF_EXCHANGE.md) and [exchange data](../reports/bressloff-exchange.json). With unit RMS and quadratic feedback, the finite contoured cubic gap is approximately −0.028721 − 1.35879 b². | This is an expansion about the chosen shifted logistic response. The paper's small-quadratic ordering places some of this feedback at higher order. Avoid equating this coefficient in magnitude with B. |
| D. Full-field transverse crossing | [Exchange data](../reports/bressloff-exchange.json), b = 0.01. At e ≈ 0.0002491251 the smaller finite contoured rate crosses upward while the other is +0.000016660. For the scalar control the larger crosses downward at e ≈ 0.0003793841 while the other is −0.000741248. | The scalar control keeps only the constant angular harmonic. Its behavior cannot stand for every non-contoured solution. The 72 positive leading rates in the contoured checks include two grids of the same settings. They do not form 72 independent realizations or a continuous gain bound. |
| E. Schematic scale check | [Comparison](../docs/BRESSLOFF_FIGURE38.md) and [measurements](../reports/bressloff-figure38.json). For d > 0 the cubic ratio of hexagon and roll transition distances from onset is 3 + d/a > 3. The diagram gives 1.017 with a marker-size range of 0.904–1.144. | This tests proportional spacing under linear axes. The interval quantifies drawing dimensions only. Figure 38 has no calibrated numerical gain axis. The ratio for the smaller roll crossing in D compares a different event. |
| F. Connection supported numerically | [Continuation](../docs/BRESSLOFF_CONNECTION.md) and [fields and junction metrics](../reports/bressloff-connection.json). The 10% pattern traces to a zero-phase hexagon through a sampled turn near 0.06405% and a junction near 0.07097%. At 6% the N = 99 solutions match within 3.37 × 10⁻¹³ relative L² after half-cell translation. | The trace joins calculations at several cutoffs. The low-gain turn and junction were followed on N = 19, with separate refinements. Agreement at equal gain tests the match within the discretization. The entire rectangular connection to the roll remains open. |

## Historical stability and convergence checks outside the paper

| Claim and status | Check against the evidence | Limit on the conclusion |
|---|---|---|
| G. Conditional finite-band stability | [Phase coverage](../docs/BRESSLOFF_CLOSURE.md) and [data](../reports/bressloff-closure.json) concern one corrected 10% equilibrium at b = 0.01, N = 99 per spatial axis, 48 orientations and 96 aperture nodes. The small-shift analysis, outer interpolation with 294 vertices and edge treatment give negative growth away from zero under stated assumptions. | Two translations are neutral at zero. No uniform negative margin survives as shift tends to zero. Retain the 5 × 10⁻⁶ spectral and 10⁻⁶ root-transfer allowances, the central gap assumptions and arithmetic qualifications. A small eigenpair residual cannot exclude a faster unobserved mode. |
| H. Independent check on a restricted spectrum | [Three-shift check](../docs/BRESSLOFF_GUARD.md) and [guard data](../reports/bressloff-guard.json). No projected mode at or above −0.0015 was detected at the three shifts. A conditional miss bound of 1.312 × 10⁻⁵ uses an ideal sampling model and unverified 10⁻⁹ error bounds. | These are compressed operators with the sampled translations removed. The bound is neither a posterior probability of stability nor a check of every uncompressed outer vertex. |
| I. Joint refinement benchmark | [Joint study](../docs/BRESSLOFF_JOINT.md) and [data](../reports/bressloff-joint.json) at 26.44665676° and 1/128 of critical wavenumber. N = 207 to 225 with 1,930 and 2,101 aperture nodes respectively and 48 orientations. The field changed by 0.022855% and the rate by 0.11100%, with conditional range 0.10439–0.11761%. Both computed rates are negative. | For **this pair** the field meets the 0.1% criterion and the weak rate misses it. This is a fixed-direction test. Reconcile any subsequent pairs separately and report orientation-count variation independently of aperture quadrature. A passing pair alone cannot establish continuum stability. |
| J. Optional illustration audit | [Retinal comparison](../docs/BRESSLOFF_RETINAL.md) and [data](../reports/bressloff-retinal.json). Mean stroke-direction error for the specified Figure 34b comparison is 0.144° in the author version versus 44.805° in the journal. | State edition, geometric convention and figure. This finding cannot establish dynamical selection or the intended Figure 38 branch. Keep separate from A–I. |

## Before submission

- [x] Recheck the typeset even overlap and the following sign inference across both editions. See the [edition note](novelty-review.md#edition-check).
- [x] Rerun the main numerical reports from the pinned archive and verify the figure measurements separately. See the [replay details](README.md#review-on-17-december-2026).
- [x] Attribute the regular hexagon thresholds to [Matthews](https://arxiv.org/pdf/patt-sol/9703002) and distinguish the sign regimes for the two contoured kernels and the scalar control.
- [x] Check [bibliography metadata and indexed citations](citations/README.md) and compare [candidate journals](journal-options.md).
- [ ] Have a second reader derive the transverse block from the source with explicit eigenvector, sign and gain conventions, then check the correspondence between editions. Resolve or disclose remaining [questions for the authors](novelty-review.md#questions-for-a-future-letter).
- [ ] Record the selected model, alternative interpretations of kernel widths and ray weights, parity gap, response expansion, and regime where each claim applies. Keep continuum, discretization and solver errors separate.
- [ ] Repeat the documented replay in a clean environment on a second machine and review any platform-dependent differences.
- [ ] For a future continuation paper, match each displayed branch to a full field at equal gain with symmetry registration, retained grid, residual and phase invariant. If the full connection is claimed, resolve the different triad-product signs along the proposed path and validate the junctions independently.
- [ ] For an unconditional spectral claim, bound missing modes, integration and root errors, interpolation and arithmetic throughout the stated domain. Otherwise keep G explicitly conditional. Report nonconvergence or incomplete runs alongside successful ones.
- [ ] Audit citations, earlier corrections and dates once more. Check rights for each artifact and restrict figures to eligible material. Agree on contributions, authorship, disclosure of computational assistance and a usable data availability statement before circulation.

A short paper can focus on A–E. F–I support a broader numerical study if the discretizations and conditions remain explicit. Treating F–I as a proof of the topology or continuum stability of the original drawing would exceed the available evidence.
