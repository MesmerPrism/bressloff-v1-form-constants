# Independent checks and remaining evidence gaps

The [follow-up coupled study](COUPLED_LAB.md) adds a fixed image measurement,
branch continuation and a new high-gain shooting solver. Its later results
supersede the exploratory convergence limits below.

12 December 2026 · [Open the local viewer](../viewer/validation.html) through the [lab server](../README.md).

The new checks leave the published-site assets and default Rust presets unchanged. These are exploratory analyses. A verified equation, a close match between two source panels and a prediction of perception require different evidence.

| Question | Finding | Limit |
|---|---|---|
| [Rule spatial scale](RULE_INDEPENDENT_VALIDATION.md) | Across two boundaries at each of 11 periods, measuring β in excitatory widths gives RMS 0.00190. The previous scale gives 0.05007. | This tests Figure 8D independently of the 8C fit. Amplitude conventions differ between panels. Figure 10 cubic signs disagree with the schematic under the tested reduction. |
| [Bressloff geometry and branches](BRESSLOFF_HOLDOUT.md) | All 16 retinal panels exhibit the predicted repetition. Eleven of 12 contour comparisons have mean axial error below 0.25°. | The retinal 33b and 34b axes nearly coincide even though the cortical axes differ by 45°. These are source-to-source tests. The Rust raster has larger errors. Higher-order selection depends on an undetermined coefficient. |
| [Localized stripes](NICKS_VALIDATION.md) | Nicks Figure 10 decays in all 12 baseline runs. The separate stationary Tamekue model converges in all four cases with a longer final run. | The published Nicks pattern would require a change to the tested conventions. The source of that difference remains unknown. |
| [MacKay and Bolelli](../reports/localized-validation.json) | The independent quartic agrees with the Rust poles. The third plotted scale differs in all three quantities. Saturation reduces zero-contour displacement. | The alternative scale is a diagnostic inference. No alternative parameters are substituted in the main calculation. |
| [External observations](../reports/empirical-validation.json) | Human ratings and the simulated ring have different peak conditions. The ring misses two of three reported mouse resonance frequencies. | Neither spatial contrast nor mean excitation directly measures human reports or fluorescence. |

## Bolelli and Prandi

For [Figure 5 and Eq. 88](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig5), let a = √2 π σ₁, σ₂ = 2σ₁ and v = exp(−a²z²). The equation reduces to v⁴ − v + 1 + iλ = 0. We enumerate four roots, the nearest logarithm sheets and their reflected partners. Choosing the first-quadrant pole with least attenuation agrees with the independent Rust complex solve within 1.37 × 10⁻¹¹ over 30 cases.

A fixed tick calibration samples 16 columns at λ = 20, 25, …, 95 in each panel. One orange real-part sample is unavailable. The outer colored edge, corrected by one pixel, separates the solid curve from its dashed approximation. These are raster measurements with several pixels of uncertainty from thickness, compression, tick calibration and ambiguity near coincident lines.

| Third curve observable | Median absolute error at printed a = 0.4 | At candidate a = 0.3 | Inferred a, rounded |
|---|---:|---:|---:|
| Real part | 20.36 px | 3.80 px | 0.31 |
| Imaginary part | 52.48 px | 0.55 px | 0.30 |
| Width | 29.78 px | 2.42 px | 0.31 |

The first two families have median errors of 0.43–2.50 pixels. Since the poles scale inversely with a and the width scales directly, a single change from (0.4, 0.8) to (0.3, 0.6) before division by √2 π explains most of the discrepancy. This candidate came from looking at the width. The real and imaginary parts are corroborating measurements from the same figure. Only the original plotting code could confirm the cause.

[Figure 6](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig6) compares static and periodic input. For the oscillating half-space contribution alone we solve the resolvent on 16,384 cells over [−20a, 20a), measuring phase slope between a and 2a. For a = 0.2 the first static zero spacing is 0.16575. At λ = 100 only one real-part crossing clears the numerical floor in the search interval, so a second spacing is unavailable. With exp(+iλt) and increasing log radius, local phase velocity is about −20.87 log-radius units per model time. The amplitude near the end of the band is below 10⁻⁹. This is a local phase diagnostic, with no visibility claim.

For [Figure 8](https://link.springer.com/article/10.1007/s10851-025-01257-7#Fig8) we split at x₁ = 5, use λ = 60, k = μ = 1 and set the otherwise unspecified carrier ζ to 1. One periodic transverse unit and 20 longitudinal units give a second seam at the outer boundary. We subtract the uniform oscillatory solution analytically, step the remainder with explicit midpoint and retain both cortical sign switches and an annular log-radius projection. The projection places the seam at radius 0.4, wraps one grating period around a circle, and samples radii 0.05–1. Its binary switch fraction depends on phase sampling and near-zero values.

The caption clips s to [−1.5, 3]. The remark clips 3s to [−1.5, 1]. Both are compared with the identity. At 320 × 16 with 12 steps per period and 640 × 32 with 24, the linear and caption solutions close within 10⁻⁸ by period 251. Their far-field amplitude agrees with 1/√3601 to within 2 × 10⁻¹⁴. The high-slope reading retains a cycle defect above 10⁻³ after 600 periods from a static start. The warm control initializes from a phase-averaged response and measures closure with the original time-dependent equation. Neither a finite-time defect nor one converged initialization establishes uniqueness.

The warm control reaches the criterion on the coarse grid after 1,333 periods. The fine grid reaches 6.46 × 10⁻⁷ after 3,000 periods and misses the 10⁻⁸ criterion. The model's long transient and grid dependence make the caption and remark materially different tests.

## Stationary MacKay controls

The [2024 model, Figures 5–8](https://arxiv.org/pdf/2311.07338) uses a carrier of period 0.4. Rotating the target into the same frame as the rays permits an exact periodic reduction along the carrier direction. The 32 runs cross two stimuli, two transfer functions, localized or absent perturbation, periodic or zero exterior in the other direction, and cell sizes 0.02 and 0.01. The carrier is always periodic. The finite control consequently tests one boundary direction.

At 0.01 spacing, the peak displacement of a descending zero outside the perturbed region falls from 0.000165 to 0.000061 for rays and from 0.000162 to about 0.000058 for targets when replacing the identity by s/(1+|s|). We interpolate between adjacent samples. These displacements are much smaller than one cell, so they measure changes of an interpolant. The unperturbed controls preserve the zero position. This experiment measures simultaneous steady responses, without modeling an afterimage.

## Independent observations

See the [2026 research update](FLICKER_RESEARCH_2026.md) for Hewitt's
image-recreation experiments and the later peer-reviewed questionnaire.

**Human geometry.** The [Amaya et al. study](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0284271) links the [OSF workbook](https://osf.io/download/sfh89/). The 480 rows form a balanced design with 20 participants, two sessions and 12 conditions. Average tunnels, spirals, grids and cobwebs within each session, average sessions within participant, then compute group means and standard errors. The file codes R, N and F are interpreted as rhythmic, normal jitter and paired flashes respectively. Item scores use the deposited coding. No participant-level data are included in the report.

The 64-site Rule ring uses normalized Gaussian kernels with widths 2 and 5, E/I time constants of 10 and 20 ms, four seeds per condition and 30% duty. Synthetic gaps are regular, truncated Gaussian or paired with exponential intervening gaps. Each one-second block is normalized to equal total drive, including a final singleton at 3 Hz. The excited population's mean spatial standard deviation is measured over seconds 2–4. This short model experiment differs from the two-minute study and uses synthetic timing. No parameters were optimized against the ratings.

Periodic group means at 3, 8, 10 and 18 Hz are 13.21, 42.81, 58.95 and 57.91. The corresponding simulated contrasts are about 0.000047, 0.103, 0.000048 and 0.145. The 12-condition Spearman correlation is 0.385, falling to 0.350 at half the time step and 0.084 at drive 0.36. The raw direction agrees on seven of eight periodic-versus-irregular contrasts at drive 0.6. Several contrasts compare near-zero values, so signs alone would overstate agreement. No significance or individual-level prediction is claimed.

The [timing follow-up](TEMPORAL.md) corrected a binning error when two pulses touched inside a sample. Adding both fractional contributions restores 30% duty. The earlier low-drive correlation was 0.126. No observed ratings changed.

**Human motion.** [Pearson et al., experiment 3B](https://elifesciences.org/articles/17072.pdf) report three radii and an estimated cortical speed of 56 mm/s. We approximate one turn by 2πr × 17.3/(r+0.75) mm using [linear cortical magnification](https://www.uab.edu/vsrc/images/Labs/SincichLab/Adams.Sincich.Horton.2007.JNs.pdf). A constant 56 mm/s would imply half-turn times of 0.866, 0.887 and 0.901 seconds. These are geometric references, not independent speed predictions. The projected 10 Hz ring uses a provisional 1 mm/cell, four seeds per radius and no motion-selective readout. A signed speed requires a nonzero temporal peak, RMS ≥ 0.001 and opposite-sideband asymmetry ≥ 0.5. Equal sidebands describe a standing wave.

All 12 ring probes fall below the amplitude criterion. The largest spectral amplitude was 0.000088. Reporting a fitted speed from these runs would be misleading.

**Mouse physiology.** [Gulbinaite et al.](https://pubmed.ncbi.nlm.nih.gov/39255789/) report 8, 15 and 33 Hz peaks. A 2–50 Hz scan in 1 Hz steps at effective drive 0.6 gives local maxima at 3, 8, 11, 21 and 26 Hz in the temporal fundamental of spatially averaged excitation. These are unthresholded local maxima from one seed. At 30 Hz the model's strongest nonuniform component spans 21.3 cells per period. The approximately 1 mm observed spacing cannot independently determine a cell scale and then serve as a validation target. This comparison uses published summaries. The [Dryad archive](https://doi.org/10.5061/dryad.vdncjsz42) lists about 115 GB for flicker recordings, which were not reprocessed.

## Reproducibility

Use Python with NumPy and SciPy. PyMuPDF is needed for licensed panel checks. The OSF workbook import uses openpyxl. Public-data runs reuse the checked aggregate cells. The optional original workbook command rechecks the input schema, balance, means and file hash. Keep the workbook and licensed papers in ignored storage.

```powershell
python -m unittest discover -s tools
python tools/empirical.py --out "$env:TEMP/empirical-validation.json"
python tools/recreations.py --out "$env:TEMP/recreation-checks.json"
python tools/empirical.py --workbook private/empirical/sves.xlsx --out "$env:TEMP/empirical-import.json"
python tools/localized_validation.py --out "$env:TEMP/localized-validation.json"
python tools/localized_validation.py --audit
python tools/nicks_validation.py --out "$env:TEMP/nicks-independent-validation.json"
python tools/rule_validation.py --out "$env:TEMP/rule-independent-validation.json"
python tools/bressloff_holdout.py --output "$env:TEMP/bressloff-holdout.json"
```

Compare outputs with the six local reports before replacing any file. The Bressloff holdout and optional Bolelli panel audit require the corresponding source PDFs. The recreation check additionally requires Pillow and the two public archives described in the [research update](FLICKER_RESEARCH_2026.md). The primary Rust regeneration workflow remains separate.

## Remaining questions

The next decisive evidence would be the Nicks Figure 10 and Bolelli Figure 5 plotting conventions, a derivation of the higher-order Bressloff coefficient, and independent spatial units for the dynamic models. The [coverage inventory](SOURCE_COVERAGE_REVIEW.md) also lists longer-term experiments, including full 2D phase boundaries, unstable branch continuation, motion adaptation and drawing-class comparisons. None of those claims follows from the checks here.
