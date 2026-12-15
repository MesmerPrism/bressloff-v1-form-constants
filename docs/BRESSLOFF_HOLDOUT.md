# Bressloff geometry and branch checks

Review dated 2026-12-12. [Local diagnostic report](../reports/bressloff-holdout.json) · [Primary article and figure numbering](https://doi.org/10.1098/rstb.2000.0769)

The cortical panels predict the dominant spatial repetition in all 16 visual-field panels. Eleven of the twelve contoured pairs agree in orientation to within 0.25° on average. **The exception is 24b → 34b.** Its orientation differs by nearly 45° despite strong spatial agreement. This is a check of consistency between two sets of published figures. The [generated stills](../reports/figure-targets/README.md) remain subject to their own six criteria. No calibration claim follows from this analysis.

## What transfers from cortex to visual field

The test fixes all fitted frequencies and axis families from Figures 19–26 before reading Figures 29–36. Because the figures were known during method design, this is a parameter holdout. The test uses the annulus from 15% to 90% of panel radius, maps positions into log radius and polar angle, and ignores global translation by taking absolute Fourier amplitudes. The control increases angular order by one while holding the radial slope fixed.

For scalar panels, use the requested number of strongest separated cortical modes, one for rolls, two for square and rhombic patterns and three for hexagons. Evaluate each mode on 256 log radii and 720 angles after removing mean intensity. The last column uses the identical probe on fitted Rust v3 images. Their fit used the retinal panels, so those values are descriptive.

| Cortical → retinal | Cortical mode pairs (log-radius slope, angular order) | Retinal amplitude | Adjacent control | Rust v3 amplitude |
|---|---|---|---|---|
| 19a → 29a | (−18.05, 3), (3.01, 18) | .195, .193 | .018, .019 | .001, .033 |
| 19b → 29b | (0, 36) | .285 | .035 | .271 |
| 20a → 30a | (22.11, 18), (−28.29, 3) | .188, .188 | .004, .004 | .008, .150 |
| 20b → 30b | (13.89, 18), (−8.68, 21), (−22.58, 3) | .162, .162, .163 | .010, .011, .010 | .006, .001, .093 |

The Rust roll preserves the 36-fold mode. The square loses both dominant modes, and the rhombus and hexagon preserve only part of the predicted spectrum. These discrepancies motivate fitting wave vectors before adjusting image thresholds.

For contours, select the shortest strong reciprocal vector of the cortical stroke centers and evaluate its normalized complex moment at the retinal centers. Each of the 12 retinal panels scores at least 0.9939, against at most 0.0678 for the adjacent order. This measures a single repeated spacing per panel. It cannot establish full lattice agreement. The scalar and point measurements have different normalizations.

Infer the smallest evenly spaced family of axial orientations with circular concentration above 0.95 in the cortical panel. At each retinal stroke, subtract the polar angle and measure distance to the nearest learned axis modulo 180°. The control omits the angle subtraction. The metric ignores stroke length, phase and the assignment of specific axes to individual lattice sites.

| Panels | Mean error a / b (degrees) | Without transport a / b (degrees) |
|---|---|---|
| 21 → 31 | 0.101 / 0.107 | 21.62 / 21.62 |
| 22 → 32 | 0.127 / 0.148 | 21.70 / 21.63 |
| 23 → 33 | 0.133 / 0.196 | 10.81 / 22.23 |
| 24 → 34 | 0.144 / **44.805** | 10.83 / 22.77 |
| 25 → 35 | 0.160 / 0.244 | 14.85 / 14.87 |
| 26 → 36 | 0.219 / 0.086 | 7.76 / 15.30 |

### Why 34b needs separate treatment

The even and odd cortical rhombic rolls have the same normal near 22.50°. Their preferred axes are +22.50° and −22.50° modulo 90°. Pairing their 3,176 stroke centers by position alone yields a mean axial difference of 45.0015°. In the retinal annulus, the same comparison of 33b and 34b yields **0.0115°** across 895 matched strokes. The maximum center separation is 0.00019 in log-radius and angle coordinates. The two retinal samples are nearly duplicates by these measures. This observation alone cannot identify the cause.

As a post hoc test, estimate orientation from the actual [v3 renderer](../rust-v1-sim/src/models/bressloff/geometry.rs) masks. At occupied sampling centers compare cardinal and diagonal neighbors, then remove polar rotation using the fourth angular harmonic. Its magnitude is 0.378 for 33b and 0.436 for 34b. Rotate the resulting axial estimate by the difference between the cortical normal and the current fitted normal (90°). A second test adds 45° to that adjusted estimate. The table gives mean absolute differences from the corresponding retinal axes in degrees.

| Panel | Original Rust raster | Adjust normal only | Also shift axes by 45° |
|---|---|---|---|
| 33b | 22.504 | 0.196 | 44.804 |
| 34b | 23.433 | 44.065 | 0.935 |

These are orientation probes on existing raster data. They do not rerender or optimize pixel masks. The 45° shift helps only the odd retinal panel and contradicts its cortical counterpart. Keep the odd preset, retain the discrepancy and seek an independent reference before using 34b to select parity.

## Dispersion and branch selection

The [independent calculation](../tools/bressloff_branches.py) uses scaled modified Bessel functions for the two Gaussian spectra. With widths 1 and 3, define `Wn = (ive(n, q²/4) − A_lat ive(n, 9q²/4))/2`. Multiply W2 by `sin(4s)/(4s)` for angular half-width s, with limit one at zero. The first-order even, odd and bulk thresholds are the reciprocals of `1 + 0.4 (W0 + W2)`, `1 + 0.4 (W0 − W2)` and `1 + 0.4 W0`.

* Figures 16a and 17 agree with the [Rust marginal curves](../reports/paper-calibration.json) to within 4.45 × 10⁻¹⁶ at shared sample points. This verifies agreement of implementations.
* Figure 16b varies lateral inhibition. The small-q curvature changes sign at 1/9. Searching q from 0 to 5 in steps of 0.001 gives critical q of 0.888 and 1.064 for even and odd at unit inhibition. Against 89 interpolated reference values per branch from 0.11 to 0.99, RMS q errors are 0.00782 and 0.00916. Maximum errors are 0.0734 and 0.0859. Sparse sampling near onset limits this comparison.
* Figure 18 gives a bulk minimum near q = 0.996 and μ = 0.9085 at unit inhibition. Across 197 reference samples from q = 0.025 to 4.925, RMS μ error is 0.00139 and maximum absolute error is 0.00317. The source comparisons include plotting and registration uncertainty.

For Figure 38 the computed cubic gap `2γhex − γ0` is −0.00305. Holding γ0 fixed, γhex would need to rise 0.817% to reach degeneracy. A positive gap would be needed for the proposed roll exchange. For Figure 40 the gap is −0.01322 and the corresponding increase is 3.584%. These are sensitivity calculations. Neither change is applied.

The odd equal-amplitude branch requires higher-order information to separate the zero hexagon and triangle. Following the odd hexagonal normal form in [Bressloff et al., Nonlinearity, Table 21](https://case.edu/artsci/math/thomas/BressloffCowanGolubitskyThomas2001Nonlinearity.pdf), isolate the resonant quintic term and set the other higher-order corrections to zero. For cyclic j, k, l, use

```text
Fj = (λ − γ0 |zj|² − 2 γhex (|zk|² + |zl|²)) zj + η conjugate(zj (zk zl)²)
```

Set all zj to r or ir respectively and choose λ for stationarity. Central differences in all six real coordinates with step 10⁻⁵ r recover a collective phase eigenvalue of −6ηr⁴ for the zero hexagon and +6ηr⁴ for the triangle. The other two phase modes are neutral. For hypothetical η = ±0.1, halving r from 0.1 to 0.05 reduces the magnitude from 0.00006 to 0.00000375. At η = 0 the third phase mode is neutral too. The sign test is conditional. Determining the sign from the full model requires the higher-order solvability coefficients or independent near-onset dynamics.

## Reproduce

Run the standalone controls with Python 3.10+, NumPy and SciPy. The last two commands additionally require PyMuPDF and an authorized local copy of the primary article in the location configured by the existing stability tool.

```powershell
python -m unittest discover -s tools -p test_bressloff_holdout.py
python tools/bressloff_branches.py
python tools/bressloff_branches.py --reference
python tools/bressloff_holdout.py --output reports/bressloff-holdout.json
```

The local report contains summary statistics and generated calculations. In `panels`, each `modes` entry stores a cortical fit, retinal response and adjacent control. Scalar panels include `rust_v3_response`. Contoured panels add `axes`, `mean_axial_error_deg` and `without_transport_deg`. The two rhombic rolls add `roll_control`. The top-level `roll_pair` compares the two source rolls within each domain. The `branches` object records marginal curves, source residuals, cubic gaps and conditional eigenvalues. All results are diagnostic.
