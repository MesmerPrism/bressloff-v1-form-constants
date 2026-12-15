# Cortical synthesis and odd branch selection

2026-12-12 · [Local diagnostic report](../reports/bressloff-refinement.json) · [Earlier transfer test](BRESSLOFF_HOLDOUT.md)

**Spatial repetition improves, while exact overlap falls.** Across twelve contour panels the mean cosine similarity of log-polar amplitude spectra rises from 0.416 to 0.746. Mean foreground Dice falls from 0.469 to 0.203. The new renderer can predict repeated structure from cortical parameters. Absolute alignment and stroke coverage remain unresolved. Keep the existing six image criteria and the odd 34b label.

**The tested field favors the zero hexagon.** A fifth-order calculation for the centered tanh field gives a positive resonant coefficient. A second smooth response with exactly the same linear and cubic terms reverses the selection. Neither supplies a measured coefficient for [Bressloff et al. (2001), Figure 40](https://doi.org/10.1098/rstb.2000.0769).

## What changed in the renderer

The [generator](../tools/bressloff_refine.py) finishes all sixteen masks from Figures 19–26 before opening any assessment targets. The figures were known in advance. This is a holdout of fit parameters, with a new spectral metric added for this experiment. No retinal parameters are optimized. Rust v3 is a comparison arm previously fitted on those retinal panels.

* Four scalar masks sum equal-amplitude, zero-phase cosines for the cortical frequency pairs at log radius and polar angle. A fixed zero threshold defines the foreground. All eight fitted modes are present, with amplitudes from 0.161 to 0.278.
* For contours, partition orientations into evenly spaced axes. For each axis infer two independent reciprocal vectors from its cortical lattice, round to 0.01 and quantize offsets to twelfths of a cell around the bounding-box center. Axes round to half degrees. Enumerate new integer cells on the log-polar cylinder, rotate each axis by the polar angle, then draw one-pixel strokes with length seven pixels times normalized radius. This produces a new disk raster with an explicit center and brush convention.
* The earlier annulus and fitted frequency probes stay fixed. All twelve new vector lattices score above 0.9999 at the locked mode. Nearest-axis errors remain below 0.25° for eleven panels. The odd roll 34b retains the approximately 44.8° discrepancy with the retinal illustration. Matching frequencies alone cannot validate a mapping of axes to locations.

The comparison uses identical 192 × 192 binary grids. For the spectrum, resample at 256 log radii from 15% to 90% radius and 720 azimuths. Subtract the mean, apply a radial Hann window and compute cosine similarity of two-dimensional Fourier magnitudes. Magnitudes discard global phase. Dice uses the entire raster and is sensitive to absolute placement and foreground area.

| Panels | Mean spectrum v3 → new | Mean Dice v3 → new | Higher spectrum | Higher Dice |
|---|---|---|---|---|
| 31–36, contoured | 0.416 → 0.746 | 0.469 → 0.203 | 12 / 12 | 1 / 12 |
| 29–36, all | 0.447 → 0.798 | 0.536 → 0.244 | 15 / 16 | 1 / 16 |

Only 29b loses spectral similarity, from 0.980 to 0.938. Only 33b gains exact overlap, from 0.422 to 0.510. New contour masks fill 3–19% of pixels compared with 48–80% for v3. A future alignment test needs an independently specified radial origin, mark width and threshold. Choosing them from the retinal masks would compromise this holdout.

## Computing the sign

This calculation extends the [planform kernel](../rust-v1-sim/src/models/bressloff/planform.rs) and [repository response convention](../rust-v1-sim/src/payload.rs) with explicit modeling choices. The dynamics have unit decay and a centered, slope-normalized logistic response,

```text
du/dt = −u + K S(u)
S(u) = tanh(u) = u + c3 u³ + c5 u⁵ + …
c3 = −1/3,   c5 = 2/15
```

In the angular Fourier basis the local contribution is the difference of Gaussian coefficients with widths 20° and 60°. For spatial wave vector k, let t be its projection on the preferred direction. The lateral term in angular coordinates is diagonal with entries `β (exp(−t²/2) − exp(−w²t²/2))/2`. Here β = 0.35 and w = 1.5, matching the odd Figure 40 planform settings. Normalize the complete kernel by the reciprocal peak eigenvalue to obtain K. This continuous spectral field omits the viewer's finite connectivity stencil and assumes zero angular spread.

On a hexagonal torus use three unit-RMS critical vectors with wave vectors summing to zero. At each of the six signed roots remove the critical component from the stable solve. Let U denote the sum of those critical waves with common amplitude one and phase θ. Odd symmetry eliminates quadratic terms. The cubic stable correction and projected fifth-order drift are

```text
V = (I − K)⁻¹ Q K (c3 U³)
H(θ) = exp(−iθ) P₁ K (c5 U⁵ + 3 c3 U² V)
η = Re[H(0) − H(π/2)] / 2 = −Im H(π/12)
```

Q removes critical directions. P₁ is the first critical Fourier and orientation projection. The stable correction is evaluated on all 37 wave vectors through the cubic shell. The projection of the direct resonance independently equals 30 c5 times the angular mean of the product of the three squared eigenvectors. Cubic dynamics also appear in the invariance equation at order five, but the derivative of the complementary correction takes values in the stable subspace and vanishes under P₁.

The [odd hexagonal sign convention in Table 21](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf) assigns positive η to the zero hexagon when the cubic gap is negative. At 72 orientations q = 1.56047, onset gain = 1.39608 and the gap is −0.05024. Direct and mediated terms are +0.92123 and +107.01124, giving **η = +107.93247**. The stable complement has a narrow gap of 0.02064 on the sampled shells. Coefficient magnitudes depend on the unit-RMS convention. Refining from 24 to 72 orientations changes η by less than 0.00001. The wider Figure 16 kernel (w = 3, β = 0.4) gives +65.7018.

### Independent nonlinear check and limitation

At fixed critical amplitude r and phase π/12, iterate the full complementary equation `u ← r U + Q K tanh(u)` on a 13 × 13 torus with 24 orientations, to a maximum step below 10⁻¹⁴. Its operator norm after projection is below 0.980. This relaxation shares the critical basis and kernel, but uses neither the polynomial expansion nor the cubic inverse in the nonlinear updates. Projecting the imaginary drift and dividing by −r⁵ yields 106.804, 107.648 and 107.861 as r halves from 0.004 to 0.001. This checks the limiting coefficient without asserting finite-amplitude branch stability.

Keeping all lower orders fixed, η changes sign near c5 = −15.488. As an explicit stress test, choose `S(u) = tanh(u / (1 + 100 u⁴)^(1/4))`. It is smooth, increasing and bounded, with c5 = 2/15 − 25. This deliberately crosses the predicted threshold and gives η = −64.798, selecting the triangle. Nonlinear relaxation at r = 0.001 gives −64.328. This counterexample explains why a cubic calculation alone cannot establish the Figure 40 target. The author-specific response and normalization remain unresolved.

## Reproduce

Python 3.10+, NumPy and SciPy suffice for the branch analysis and tests. The last command also requires PyMuPDF, authorized local source access and the existing registered comparison masks.

```powershell
python tools/bressloff_refine_branch.py
python -m unittest discover -s tools -p test_bressloff_refine.py
python tools/bressloff_refine.py --output reports/bressloff-refinement.json
```

The local JSON stores generated masks packed in row-major order, most significant bit first, then base64 encoded. Each panel contains v3 and refined metrics. The branch section records angular refinements, an alternative kernel, full nonlinear checks and a sensitivity example. No source pixels or individual source strokes are included.
