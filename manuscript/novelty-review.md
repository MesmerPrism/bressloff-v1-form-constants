# Figure 38 and the sign of the roll stability gap

Literature and algebra review, 13 December 2026. Working note for the first paper.

## The claim worth testing

[Bressloff, Cowan, Golubitsky, Thomas and Wiener (2001), *Geometric visual hallucinations, Euclidean symmetry and the functional architecture of striate cortex*](https://doi.org/10.1098/rstb.2000.0769) discuss an exchange of stability on a hexagonal lattice. Does the even contoured roll gain stability in the cubic equations used to motivate Figure 38? The overlap printed in their paper gives the opposite sign from the inference in §6(c) for the illustrated positive third harmonic, to first order in positive lateral strength. That difference changes **which** transverse eigenvalue crosses zero. A reproducible test in a specified field model adds information beyond the algebra, as does a control that actually gains stability.

The most defensible contribution combines this conditional sign result, a comparison of both transverse rates, and a numerical continuation of the associated equilibria. The value of the continuation is in separating the existence of a solution, its connection to other solutions and its stability to other wavelengths. Each requires distinct evidence. See the [claim checklist](claim-evidence-checklist.md).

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

I searched the title and DOI with *erratum* and *corrigendum*, checked the [indexed record](https://pubmed.ncbi.nlm.nih.gov/11316482/), the author manuscript and [Bressloff's publication list](https://bressloff.github.io/publications.html), and searched combinations of *V1*, *hexagonal*, *rolls*, *anisotropic*, *hallucinations* and *numerical continuation*. I found no verified correction or published recalculation of this specific even gap in the records checked. This targeted search leaves priority open. Before submission, check the journal's linked updates and forward citations, then search mathematical review indexes and any available theses. Keep an evidence log of any earlier observation, including its normalization.

### Questions for a future letter

1. Which angular harmonic and sign were intended in the argument after Eq. 60? Is there a revised derivation or an earlier correction that we should cite?
2. Which amplitude and control-parameter normalization connects Eq. 59 to the threshold around Eq. 62? What joint ordering of β, the quadratic response and detuning was intended?
3. Were the local and lateral illustrations in Figures 14, 16, 17 and 37 meant to share one set of parameters, angular periodization and normalization? Is an original numerical parameter set available?
4. Which portions of Figure 38 reflect computed solutions, and which convey generic topology? Was the rectangular branch ever continued or tested with higher-order terms? Its stability is left open in the caption.
5. Was the exchange intended only within a chosen lattice symmetry class? Are there known sideband calculations or full-field trajectories that would constrain our branch labels?

A superscript in a text extraction cannot settle a sign dispute. Recheck typeset expressions visually with a second reader before characterizing the discrepancy as an error. Frame any submission around the explicit conditional calculation, and invite correction of our assumptions.
