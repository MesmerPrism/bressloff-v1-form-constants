# What the classical Bressloff papers test

Reviewed 2026-12-12. The strongest quantitative targets are the marginal
stability curves and eigenfunction coefficients. The drawings constrain
geometry and symmetry. The bifurcation diagrams constrain possible branches
and their stability under stated assumptions. They do not specify a sequence
of time steps, a random seed or unique image pixels.

The [2001 Philosophical Transactions article](https://doi.org/10.1098/rstb.2000.0769)
supplies the figure and equation numbers below. The [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
numbers equations by section. For example, journal Eqs. 26, 29 and 32 are
manuscript Eqs. 3.10, 3.13 and 3.16. The [2001 Nonlinearity companion](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf)
classifies symmetry and branching. The [2002 Neural Computation paper](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf)
has its own equation and figure numbering.

## What to compare

| Source | Target and scope |
|---|---|
| [2001](https://doi.org/10.1098/rstb.2000.0769), Figs. 11–15 | Connectivity, symmetry, tuning and mode splitting. Fig. 14 gives local Gaussian widths 20° and 60° with equal areas before truncation. Peak amplitude at threshold is arbitrary. |
| [2001, §3](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf), Figs. 16a, 17 | First-order marginal curves. Compare both parities, including the losing branch. For widths 1 and 3 and lateral inhibition 1, minimizing the [analytic thresholds](../tools/bressloff_branches.py) gives odd onset near (q, μ) = (1.064, 0.893) at zero spread and even onset near (1.013, 0.905) at 60° half-width. |
| 2001, Figs. 16b, 18 | Sweep lateral inhibition for both preferred wave numbers, including q = 0. For these widths the q² coefficient of L₀ is (9A − 1)/8 and L₂ starts at q⁴, so the curvature switches at A = 1/9. Fig. 18 is the distinct p = 0 bulk case, with β = 0.4 W₀ and α/(σ₁ W₀) = 1. It requires W₀ to dominate the local spectrum. |
| [2001, §§4–5](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf), Figs. 19–26 and 29–36 | Axial eigenfunctions and their visual-field images. The scalar square/roll and rhombus/hexagon use the position map. Even and odd squares and rhombi, each with a roll, and the two pairs of hexagonal-lattice states also transform orientation. Figs. 27–28 explain the geometry. A depicted state may be unstable. |
| [2001, §6](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf), Figs. 37, 39 | Quantitative first-order coefficients u₃⁺ and u₃⁻ evaluated at the critical wave number under Fig. 17 and Fig. 16 conventions respectively. Distinguish u₃ from the actual harmonic amplitude βu₃. An absolute coefficient also depends on the local spectral gaps. |
| 2001, Figs. 38, 40 | Qualitative diagrams. Compare the branch types, direction, phase degeneracy and conditional stability described below. Neither caption gives a numerical continuation dataset. |
| [Nonlinearity](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf), Figs. 2–6 and §6 | Rhombic, square and hexagonal symmetry types, including rectangles and triangles. Table 21 gives conditional stability information. The general equivariant system leaves model-dependent coefficients to be calculated. |
| [2002](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf), Fig. 4 and Table 1 | Compare local orientation modes p = 0 and p = 1, spatially uniform and periodic states. A p = 1 scan with strictly positive q misses two essential controls. |
| 2002, Figs. 5–7 | Pair all four cortical and visual views. Roll and hexagon are scalar, honeycomb and square are orientation selective. Exclude the feathered edges in Fig. 6b from fit criteria. Fig. 7a reproduces a historical example. Fig. 7b uses an even roll on a hexagonal lattice sampled on an incommensurate square grid. A rings preset alone cannot test that mismatch. |

## From the field equation to the scan

The [2001 field equation](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
(journal Eq. 11) acts on one activity variable at each position and axial
angle φ, periodic modulo π. With no input its form is

    ∂ₜa = −αa + μ [local(σ(a)) + β lateral(σ(a))].

The local convolution integrates with dφ/π. A lateral connection keeps the
orientation channel and displaces position along its axis, optionally with
angular spread. Rotations move position and orientation together. The
sigmoid can be centered so σ(0) = 0. Write σⱼ = σ⁽ʲ⁾(0)/j! and distinguish
these Taylor coefficients from Gaussian widths. The [2002 version, Eqs. 2.1–2.5](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomasWiener2002NeuralComp.pdf)
uses a full line along the preferred orientation with coupling ν = μβ.
Eq. 2.3 includes both parities. Eq. 2.5 displays the plus choice alone.
For p > 0 the two first-order growth factors are

    G± = (λ± + α)/(μσ₁) = Wₚ + β (L₀ ± L₂ₚ) + O(β²).

Here Wₘ is the local Fourier coefficient for exp(2imφ) and Lₙ is the
lateral coefficient at q. For p = 0 there is one constant mode and its
first-order shift is βL₀. At q = 0, Lₙ vanishes for n > 0. For the
2001 Figs. 16–17 comparison use β/W₁ = 0.4 and α/(σ₁ W₁) = 1. Keep the
first-order G in the denominator of μ = α/(σ₁ G). The [existing first-order
check](../tools/bressloff_branches.py) follows this convention.

Three details affect comparisons across implementations.

1. **Angular kernel.** Journal Eq. 15 specifies Gaussian densities over
   [−π/2, π/2). Literal integration for Wₘ uses that interval and dφ/π.
   The [Rust analytical scan](../rust-v1-sim/src/models/bressloff/planform.rs)
   uses exp(−2m²ξ²) − A exp(−2m²ξ̂²) with widths in radians. This corresponds
   to a periodized Gaussian with a rescaled amplitude. A finite shortest-angle
   kernel changes the relative harmonics too. The 2002 generic transform
   after Eq. 2.2 uses a different frequency and normalization convention
   from the ordinary line transform of exp(−x²/(2s²))/s, which is
   √(2π) exp(−s²κ²/2). Compare spectra in common units before reusing widths.
2. **Lateral kernel.** [Journal Eqs. 5–6 and 34–36](https://doi.org/10.1098/rstb.2000.0769)
   specify two rays in space and a half-line Bessel integral for Lₙ.
   Directly summing the two rays gives 2 cos(qs cos φ), while the displayed
   integral corresponds to one cosine. Half weight on each ray, or half
   the coupling for a full unweighted line, matches the displayed spectrum
   with the same g. The same choice arises between 2002 Eqs. 2.1 and 2.3.
   A uniform spread multiplies Lₙ by sin(2nθ₀)/(2nθ₀), with limit one.
3. **Strength and length.** For the Rust 20°/60° equal-strength spectrum,
   W₁ = 0.67217335. Thus β = 0.26886934 reproduces β/W₁ = 0.4 on that
   scale. Using β = 0.4 directly assumes W₁ = 1 for the figure comparison.
   Scaling W, β and α/σ₁ together preserves μ and βuₘ. The wavelength in
   millimetres is 2π times the chosen spatial unit divided by q. With
   0.4 mm and q = 1 this gives 2.51 mm. The approximate 2.66 mm in the
   text after Eq. 35 is unsuitable as an exact conversion.

## Constant harmonic in the even branch

The [new local calculation](../reports/bressloff-concordance.json) compares
the coefficient of β² in G from the signed Fourier operator in Eq. 26 with
the printed sum in Eq. 29. Assume W₁ is an isolated maximum within each
parity. For m ≥ 2 the correction is a sum of

    (Lₘ₋₁ ± Lₘ₊₁)² / (W₁ − Wₘ).

The normalized even combination of modes +1 and −1 couples to the single
constant mode with strength √2 L₁. The odd combination cancels. Thus the
even sum adds **2 L₁²/(W₁ − W₀)**. The literal m = 0 term of Eq. 29 and
the current Rust function `branch_coupling_sum` give **4 L₁²/(W₁ − W₀)**.
Journal Eq. 32 is consistent with the first result since its unnormalized
cosine expansion gives u₀⁺ = L₁/(W₁ − W₀).

| q = 1, widths 1 and 3 | Eq. 29 literal | Normalized sum | Signed Eq. 26 limit |
|---|---:|---:|---:|
| Even, 0° | 0.04251862 | 0.03300284 | 0.03300284 |
| Odd, 0° | 0.00894179 | 0.00894179 | 0.00894179 |
| Even, 60° | 0.00525884 | 0.00363184 | 0.00363184 |
| Odd, 60° | 0.00203696 | 0.00203696 | 0.00203696 |

The [script](../tools/bressloff_concordance.py) builds the full matrix on
−10 through +10, then projects by reflection. It evaluates centered second
differences divided by two at β steps 0.01 and 0.005 and extrapolates away
the leading step error. The maximum absolute difference from the normalized
sum is below 4 × 10⁻¹¹ over eight cases including width ratio 1.5. This
checks the expansion at zero coupling for those finite matrices. It leaves
the first-order figures unchanged. Preserve literal and normalized results
under separate names whenever comparing second-order predictions.

## Geometry and branch limits

**Figure 34b.** [Section 5](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
uses two cortical hemifields of 72 × 48 mm. A lattice translation must close
around the 96 mm angular direction. Under the conformal map a tangent obeys
φ_retina = φ_cortex + θ modulo π. The captions pair the odd rhombic roll
24b with 34b. The [geometry holdout](BRESSLOFF_HOLDOUT.md) finds a
45.0015° separation of the cortical 23b and 24b strokes, yet only 0.0115°
between retinal 33b and 34b. Keep the published labels and report the
discrepancy. A unilateral 45° correction conflicts with the cortical data.
The [companion, Fig. 2](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf)
distinguishes both cortical roll parities but supplies no replacement
retinal reference.

**Figure 38.** The [even diagram, §6(c)](https://doi.org/10.1098/rstb.2000.0769)
assumes a positive quadratic triad coefficient η and depicts an exchange of
stability between hexagons and rolls via a rectangular branch. Higher terms
matter for the latter. There is also a sign problem in the accompanying
argument. Set 3α|σ₃|/σ₁ = 1 and d = 2γ₁₂₀° − γ₀. Substituting
cos(2φ) + βu₃⁺ cos(6φ) into the cubic overlap, or using manuscript Eq. 6.9,
gives d = −βu₃⁺ + O(β²). The text preceding Fig. 37 prints a **plus**
with the **odd** coefficient and then invokes positive u₃⁺ to infer positive
d. The stated conclusion does not follow for a positive even coefficient
in the weak-coupling limit. Test the diagram as a conditional normal form.
For a centered logistic at its inflection point σ₂ = 0, so a nonzero
quadratic triad term also needs a different operating point or nonlinearity.

**Figure 40.** The odd overlap gives d = +βu₃⁻ + O(β²). The
[caption and §6(d)](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
allow either hexagons or triangles for the illustrated negative gap,
with rolls and patchwork quilts unstable. Symmetry suppresses the quadratic
triad term. Cubic order alone leaves the collective phase unresolved.
The [quintic calculation](BRESSLOFF_REFINEMENT.md) selects a phase under
additional kernel and gain assumptions. Its resonant coefficient is distinct
from the quadratic η of Fig. 38. Disagreement with a triangle-only preset
does not contradict the paper.

## Implementation boundary and provenance

The [Rust dynamics stencil](../rust-v1-sim/src/payload.rs) uses periodic
spatial offsets, angular bins, fixed local widths near 0.606 and 1.538
radians, omission of the same-channel local weight, and lateral widths
derived from the zero crossing. Its clipped logistic has value 0.5 at zero.
Determine the discrete equilibrium and its gain before comparing growth
rates. The [planform scan](../rust-v1-sim/src/models/bressloff/planform.rs)
uses separate `eigen_beta` and kernel controls. Only Auto derives the
displayed wave number from the scan. Manual patterns use the requested wave
count. Test a stencil against its own Fourier symbol first, then compare
the continuum with matched gains, lengths, angular measure and ray weights.

The article texts, [author publication index](https://bressloff.github.io/publications.html),
[ModelDB citation record](https://modeldb.science/citations/66697) and
targeted public repository searches yielded no verified figure-generation
code from the original authors for these three publications. This is a
bounded search result. All numerical checks here are independent. See
the [software ledger](ORIGINAL_AUTHOR_SOFTWARE_METHODS.md) for other models.

Regenerate and test the local diagnostic without source images.

```powershell
python tools/bressloff_concordance.py --out reports/bressloff-concordance.json
python -m unittest discover -s tools -p test_bressloff_concordance.py
```
