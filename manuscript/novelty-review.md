# Figure 38 and the sign of the roll stability gap

Literature and algebra review, 17 December 2026. Working note for the first paper.

## The claim worth testing

[Bressloff, Cowan, Golubitsky, Thomas and Wiener (2001), *Geometric visual hallucinations, Euclidean symmetry and the functional architecture of striate cortex*](https://doi.org/10.1098/rstb.2000.0769) discuss an exchange of stability on a hexagonal lattice. Does the even contoured roll gain stability in the cubic equations used to motivate Figure 38? The overlap printed in their paper gives the opposite sign from the inference in §6(c) for the illustrated positive third harmonic, to first order in positive lateral strength. That difference changes **which** transverse eigenvalue crosses zero. A reproducible test in a specified field model adds information beyond the algebra, as does a control that actually gains stability.

The proposed contribution pairs the coefficient calculation with the measured direction of crossing in two angular kernels and a scalar control. The global continuation and the response to other wavelengths are separate problems. See the [claim checklist](claim-evidence-checklist.md) and [journal comparison](journal-options.md).

## What survives comparison with prior work?

**Working assessment on 17 December 2026.** A short computational paper is plausible. The evidence supports a conditional discrepancy and a measurable consequence in a particular model. We have no basis for a priority claim, a formal correction or a general revision of the theory of form constants. Paper I should stand even if Figure 38 was intended only as a schematic.

| Proposed contribution | Closest evidence | Decision for Paper I |
|---|---|---|
| Hexagons, rolls and a connecting mixed branch | [Buzano and Golubitsky (1983)](https://doi.org/10.1098/rsta.1983.0018), [Matthews (1998), §3.1 and Fig. 2](https://arxiv.org/pdf/patt-sol/9703002), [Bressloff et al. (2001), §5 and Fig. 6](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf) | Established background. The cortical symmetry paper already discusses the even hexagonal case and the role of truncation. |
| Ratio of thresholds and the two-equal-amplitude branch | [Matthews, Eq. 16](https://doi.org/10.1016/S0167-2789(97)00248-0) and [Peña and Pérez-García (2001), Eq. 20](https://doi.org/10.1103/PhysRevE.64.056213) | Attribute the ratio to the regular hexagon calculation. A constant single amplitude on a mixed branch is familiar even outside neuroscience. Use the sign of the triad product as a diagnostic in our convention. |
| Choice of sign in the cortical overlap | [Original §6(c)](https://doi.org/10.1098/rstb.2000.0769), [second rendering of the derivation](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf) and [2012 review, §5.4.4, Eq. 5.82 and Fig. 31(a)](https://doi.org/10.1088/1751-8113/45/3/033001) | Best analytical candidate. The later review discusses higher-order unfolding. Repetition of the scenario gives no independent measurement of the coefficient. Limit the discrepancy to the displayed order and stated sign of the harmonic. |
| Identity and direction of the zero in the field | [Two-rate calculation](../docs/BRESSLOFF_EXCHANGE.md), [bias sequence](../docs/BRESSLOFF_SCALING.md) and [separate implementation](../tools/bressloff_roll_replication.py) | Strongest empirical distinction within the computations. Both contoured variants gain a growing direction where the scalar control loses one. The gap between predicted and observed thresholds shrinks at small bias. The second program shares the input wavelengths, libraries and host. |
| Schematic marker spacing and global connection | [Diagram measurements](../docs/BRESSLOFF_FIGURE38.md) and [connection evidence](../docs/BRESSLOFF_CONNECTION.md) | Supporting interpretation only. The drawing supplies no calibrated gain axis. The cubic phase diagnostic cannot exclude a change of phase, passage through zero amplitude or additional bifurcations in a larger system. |

### Why the generic threshold argument is already known

For real amplitudes with positive a and η, write Zⱼ = (η/a) Aⱼ and τ = (η²/a)t. In Matthews' notation the common linear coefficient is λ = ae/η² and the cross coefficient is β_M = 1 + d/a. His β_M is unrelated to the original lateral strength β. The regular hexagon calculation assumes β_M > 1. Its roll and hexagon thresholds are 1/(β_M − 1)² and (β_M + 2)/(β_M − 1)². Their ratio is immediately 3 + d/a. We should cite this result whenever using the ratio, including any supplementary comparison with the drawing.

At b = 0.01 the printed coefficients give β_M ≈ 1.9981 for the scalar control, 0.9810 for the finite contoured field and 0.9838 for the wrapped field. Only the scalar control satisfies that inequality. Squaring the threshold denominator hides this distinction. At the zero, the companion rate −2dR² still distinguishes the cases. The negative-gap calculation follows directly from the same equations. The interesting question is which regime the specified cortical field occupies and whether the field calculation follows the prediction.

### Nearby neural-field results

The following distinctions are based on the stated models and, where indicated, abstracts. They cannot exclude a relevant calculation elsewhere in a paper.

- The [nonlocal Ginzburg–Landau reduction](https://doi.org/10.1103/PhysRevE.78.041916) and [phase reduction for orientation tuning](https://epubs.siam.org/doi/10.1137/15M1016758) make an originality claim about using reduced equations in cortical fields untenable. In the latter the phase tracks an orientation tuning peak. Our phase is the argument of a product of spatial Fourier coefficients.
- The [product-space study](https://epubs.siam.org/doi/10.1137/140976339) analyzes orientation bumps and fronts with one spatial axis. The [contrast-gradient study](https://epubs.siam.org/doi/10.1137/16M1076125) uses directed edges over a full circle. These abstract-level distinctions matter for the resonant triad and angular parity.
- [Henke et al. (2009)](https://pubmed.ncbi.nlm.nih.gov/19504122/) emphasize temporal oscillations, propagation and synaptic dynamics. [Nicks et al. (2021)](https://doi.org/10.1137/20M1366885) study sensory drive. Neither motivates equating an unforced roll eigenvalue with the frequency of a flicker hallucination. Keep driven models and perceptual claims separate.

## Short derivation for review

Use the [journal article](https://pubmed.ncbi.nlm.nih.gov/11316482/) and the [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf) together. Journal Eqs. 49, 54 and 59 correspond to manuscript Eqs. 6.3, 6.9 and 6.14. Take the positive cubic prefactor as one, the fundamental cosine coefficient as one and the critical mode to be even. In the following calculation β is the source expansion parameter. The common positive prefactor can be restored at the end.

~~~text
γ(θ) = [2 + cos(4θ) + 4β u₃⁺ cos(4θ)]/8 + O(β²)
a = γ(0)     = 3/8 + β u₃⁺/2 + O(β²)
2γ(120°)     = 3/8 − β u₃⁺/2 + O(β²)
d = 2γ(120°) − a = −β u₃⁺ + O(β²)
~~~

The cancellation at zeroth order makes the sign sensitive to the first correction. The factor cos(480°) is −1/2. Using the supplementary axial angle gives the same answer. Rescaling the real eigenfunction by a common nonzero factor c scales the raw quartic overlaps by c⁴ and preserves the sign. As a parity check the corresponding odd formula gives +β u₃⁻, consistent with the paper's negative odd gap for u₃⁻ < 0.

Write Λ for the coefficient of the linear amplitude term in the convention of Eq. 59, R > 0 for the roll amplitude and η for the quadratic triad coefficient. At Λ = a R² the two transverse growth rates are

~~~text
λ± = −d R² ± |η| R.
~~~

For d < 0 the larger rate stays positive throughout this truncation. For nonzero η the smaller one crosses **up** at R = |η|/|d|. For d > 0 the larger one crosses **down** at that amplitude. If η vanishes the two rates coincide, and if d vanishes a threshold obtained by dividing by d has no meaning. For d > 0, converting the crossing to this particular linear variable gives Λ = a (η/d)². Check the normalization of the control parameter in the discussion around Eq. 62 before equating any plotted threshold to that expression. A normalized amplitude or gain may absorb a factor.

The sign inference assumes a nonzero leading correction and sufficiently small positive β. When d approaches zero, |η|/|d| need not remain in the small-amplitude regime. State explicitly how quadratic strength scales with detuning and β. The source weak-quadratic ordering and the [fixed-bias numerical test](../docs/BRESSLOFF_EXCHANGE.md) answer different questions. At fixed bias one must account for feedback from the modes generated at quadratic order. Competing critical modes also limit a single-sector calculation. A test of the raw overlap at finite β alone would miss both issues.

## Edition check

On 17 December 2026 we compared the typeset formulas in the [journal
article](https://doi.org/10.1098/rstb.2000.0769) and [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf).
Both versions distinguish the even and odd harmonics. In the even
overlap, journal Eq. 54 and manuscript Eq. 6.9 use u₃⁺. In the statement
about the even contoured gap following journal Eq. 60 and manuscript
Eq. 6.15, both versions print a positive prefactor multiplying u₃⁻.
The subsequent argument invokes positive u₃⁺. Changing that superscript
alone cannot recover the sign obtained by subtracting the overlaps.
We do not know which convention the authors intended. This review
does not replace an independent human reading.

A targeted search for the original title and DOI with correction terms
and for hexagonal roll stability again found no verified correction.
This is insufficient to establish priority. We added the
[companion classification](https://doi.org/10.1088/0951-7715/14/4/305)
to the manuscript to separate the known symmetry types from our
coefficient calculation.

## Closest antecedents and scope

| Prior work | Relevance to the proposed result |
|---|---|
| [Ermentrout and Cowan (1979), *A mathematical theory of visual hallucination patterns*](https://pubmed.ncbi.nlm.nih.gov/486593/) | Pattern formation and the transformation from cortex to visual field have a long history. A recognizable visual pattern supplies little evidence about a particular coefficient. |
| [Bressloff, Cowan, Golubitsky and Thomas (2001), *Scalar and pseudoscalar bifurcations motivated by pattern formation on the visual cortex*](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf) | The symmetry classification and hexagonal bifurcation analysis already exist. In particular, the pseudoscalar higher-order selection conditions address a different question from the sign of the even overlap in the specified kernel. |
| [Bressloff et al. (2002), *What Geometric Visual Hallucinations Tell Us about the Visual Cortex*](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf) | Related account of contoured planforms, cortical architecture and visual mapping. Cite it for the model context. A second presentation by the same group offers no independent numerical validation. |
| [Bressloff (2002), *Bloch waves, periodic feature maps, and cortical pattern formation*](https://pubmed.ncbi.nlm.nih.gov/12190501/) | Bloch analysis in V1 is established. Here the proposed test concerns the linearization about a finite-amplitude periodic equilibrium. The earlier analysis concerns marginal instability with an imposed periodic structure. |
| [Golubitsky, Shiau and Török (2003), *Bifurcation on the Visual Cortex with Weakly Anisotropic Lateral Coupling*](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/40988.pdf) | A particularly important nearby limit. Weak anisotropy breaks the independent orientation symmetry of the isotropic problem and yields additional dynamics. See especially §4.8. Reducing total lateral strength at fixed directional spread follows a different path. Check for coincident parity eigenvalues before extending a one-mode formula to isotropic coupling. |
| [Veltz, Chossat and Faugeras (2015), *On the Effects on Cortical Spontaneous Activity of the Symmetries of the Network of Pinwheels in Visual Area V1*](https://link.springer.com/article/10.1186/s13408-015-0023-8) | Figure 1 and its discussion already address secondary bifurcations and the effect of periodic domains in a scalar model. Distinguish that control from the pinwheel problem studied in the same paper. This precedent rules out a broad claim of discovering domain sensitivity. |
| [Faugeras, Song and Veltz (2022), *Spatial and color hallucinations in a mathematical model of primary visual cortex*](https://doi.org/10.5802/crmath.289) · [full text](https://www.numdam.org/item/10.5802/crmath.289.pdf) | Numerical continuation and localized branches already appear in a V1 hallucination model with spatial and color variables. Identify the particular orientation kernel, rates and branch in any claim of novelty. |

## Correction search and questions for the authors

The [search record](citations/README.md) documents forward citations, correction checks, title and abstract screening, coverage limits and the remaining high-priority readings. No correction or independent recalculation of this specific sign was verified in the material checked. The journal's live update panel still needs a direct human check. Earlier work could change the framing from a new observation to a replication and numerical extension.

### Questions for a future letter

1. Which angular harmonic and sign were intended in the argument after Eq. 60? Is there a revised derivation or an earlier correction that we should cite?
2. Which amplitude and control-parameter normalization connects Eq. 59 to the threshold around Eq. 62? What joint ordering of β, the quadratic response and detuning was intended?
3. Were the local and lateral illustrations in Figures 14, 16, 17 and 37 meant to share one set of parameters, angular periodization and normalization? Is an original numerical parameter set available?
4. Which portions of Figure 38 reflect computed solutions, and which convey generic topology? Was the rectangular branch ever continued or tested with higher-order terms? Its stability is left open in the caption.
5. Was the exchange intended only within a chosen lattice symmetry class? Are there known sideband calculations or full-field trajectories that would constrain our branch labels?

A superscript in a text extraction cannot settle a sign dispute. Recheck typeset expressions visually with a second reader before characterizing the discrepancy as an error. Frame any submission around the explicit conditional calculation, and invite correction of our assumptions.
