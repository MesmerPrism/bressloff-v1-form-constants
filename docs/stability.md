# Bressloff stability diagnostics

The [classical reproduction study](BRESSLOFF_REPRODUCTION.md) distinguishes
the original project checks below from the paper's claims. Figure 40 allows
both phases depending on higher-order terms. The [convention check](BRESSLOFF_SOURCE_CONCORDANCE.md)
also finds a factor of two in the even constant harmonic of the legacy
second-order scan. Use the independent signed Fourier result for that coefficient.
The legacy calculation remains available to reproduce older reports.

The `calibrate` command preserves the normalized cubic baseline. Read
`runs[].curve_metrics` for Figures 16 and 17 and
`stability_reports[].curve_metrics` for Figures 37–40 and the rhombic angle
scan. A preset pass checks the named target and listed checks only. It
confers no quantitative calibration claim.

## Reproducible comparisons

From the repository root, an authorized local copy of the 2001 vector PDF and
PyMuPDF allow `python tools/stability_targets.py` to prepare four numeric
panels in the ignored tree. The extractor checks segment continuity, counts
and coordinate bounds. Inspect panel registration if the edition changes.
The source file and its derived paths stay private. Running `calibrate` without
the targets still exports the model curves and reports `source-unavailable`.
Use `--stability-targets <file>` to require an explicit numeric comparison file.

The report stores the generated samples, critical values and residual
summaries. The series order follows the named columns after q. Correlations
and RMS errors use interpolated targets on the common portion of a uniform
grid at 0.025 spacing. Critical q errors compare the model grid extremum to
the nearest source path extremum. Tick placement, line segmentation and grid
spacing limit their precision.

### Linear response

The [2001 model](https://doi.org/10.1098/rstb.2000.0769) gives the marginal
threshold and orientation coefficients in equations 29–36. The separate
first-order Figure 16a and 17 diagnostic evaluates
`mu = 1 / (1 + 0.4 (Ŵ0 ± Ŵ2))`. The top-level viewer scan includes a
second-order contribution and uses its own normalization. Its critical q
can differ from the first-order value.

Figures 37 and 39 use the same lateral kernels and compare both
`w = Ŵ0 ± Ŵ2` and `u3 = (Ŵ2 ± Ŵ4) / (W1 - W3)`. The sign check uses u3 at
the maximum of w. The local kernel gap directly scales u3. A high shape
correlation can therefore coexist with substantial absolute error.

## Branch interpretation

The normalized model sets the cubic overlap prefactor to unity and computes
`gamma(theta)` from the average product of the squared orientation
eigenfunctions. It identifies the positive part of critical growth with a
representative distance from onset. The actual sigmoid derivatives and
distance to bifurcation remain unfitted.

For square and rhombic lattices the test is the sign of
`2 gamma(theta) - gamma(0)`. Positive favors a roll, negative favors the
two-mode solution. A rendered square can therefore disagree with its stable
branch. The diagnostic samples 0–90 degrees at the stability wave number
and linearly interpolates the sign changes.

For even hexagons the quadratic overlap uses a positive normalized sigmoid
prefactor. A positive coefficient selects zero phase and a negative one
selects pi. Let `a = gamma(0)`, `g = gamma(2 pi / 3)`, `d = 2g - a`, and
`e = abs(eta_hex)`. The equal-amplitude branch satisfies
`Lambda = (a + 4g) C² - e C`. The transverse linearized roll eigenvalue
is `-d R² + e R`, with `Lambda = a R²`. A positive exchange requires
`d > 0` and `e > 0`. Substitution at amplitude `e/d` gives the roll and
hexagon thresholds `a (e/d)²` and `2(a+g) (e/d)²`. The current normalized
Figure 38 preset has negative d, so the exchange check requires review.
Figures 38 and 40 have schematic axes. Numeric source exchange errors are
unavailable.

### Odd hexagons and patchwork quilts

The odd quadratic overlap vanishes. Cubic order assigns the same modulus
to the equal-amplitude hexagon and triangle. The sign test in
[Bressloff et al., Nonlinearity 14, table 21](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf)
uses `alpha = -a` and `beta = -2g`. When d is negative the quintic
coefficient eta selects the hexagon for positive sign and triangle for
negative sign. Positive d favors rolls. A degenerate gap or unresolved
phase sign leaves the corresponding choice undetermined. This quintic eta
is independent of the even quadratic coefficient.

To explore a hypothetical negative coefficient, use a separate output:

```powershell
.\rust-v1-sim\target\release\bressloff-v1.exe calibrate --selector source_higher_order_odd_hex --odd-quintic-eta -0.1 --out "$env:TEMP\bressloff-conditional.json"
```

The alternate selector affects only odd hexagonal lattice checks in the
calibration report. Agreement is marked `conditional`. The global ranking,
viewer, and cubic amplitude curves retain their original scope. A predictive
selection needs an independent estimate of the quintic sign. The calculation
addresses generic onset on a fixed lattice and omits secondary bifurcations.

The experimental `--generator planform --pattern patchwork_quilt` option
renders the odd rectangular axial basis `(0, 1, -1)` on the hexagonal
lattice. It uses two opposite signed cosine amplitudes with normals at
±120 degrees and forces odd contoured mode. This is a translated
representative of the two-active-mode branch, unstable at generic onset.
The selector never promotes it to a stable state.
