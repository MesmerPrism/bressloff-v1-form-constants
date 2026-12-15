# Why does the model lose patterns at 11 Hz?

12 December 2026 · [Interactive comparison](../viewer/temporal.html) · [Drive study](DRIVE_SENSITIVITY.md) · [Evidence and individual differences](TEMPORAL_EVIDENCE.md) · [EEG benchmark](PHYSIOLOGY.md)

## Result

At 11 Hz the original pulses reduce the sensitivity of the recurrent excitatory pathway. Its mean sigmoid slope is **0.099**, compared with **0.168** at 40 Hz. In the [independent drive analysis](DRIVE_SENSITIVITY.md), the uniform trajectory repeats every cycle at both frequencies. Even large initial patterns disappear at 11 Hz. This behavior explains a failure of this particular coupled sheet. It gives no biological explanation for why humans experience geometric forms.

The most informative control is a **constant input of 0.16321**, the time mean of the original pulses. Removing modulation while preserving this mean gives spatial growth of **+4.262 per second**. Removing the input entirely gives **−5.302**. The strong 80 Hz result after low-pass filtering is almost identical to the constant-input result. The filter removes fast fluctuations and leaves the field at a pattern-forming operating point.

This work follows the [earlier comparison](COUPLED_LAB.md) on already examined data. It leaves the [frozen protocol](COUPLED_PROTOCOL.md), browser integrator and public assets unchanged. The new results are exploratory and remain local.

## Matched-input tests

The [temporal report](../reports/temporal.json) uses the original smooth pulses for the eight [Hewitt questionnaire frequencies](https://osf.io/2np9g/). The [Amaya et al.](https://doi.org/10.1371/journal.pone.0284271) comparison uses the four regular conditions and smooth pulses whose cycle mean is 30% of peak scale. In each comparison the nominal input coefficient is 0.8. The waveform used in the original human questionnaire cannot be reconstructed from the labels alone.

| Input | 11 Hz growth / s | 40 Hz | 80 Hz | Model peak on Hewitt grid | Geometry ρ | Detail ρ | Amaya geometry ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | −16.00 | +1.44 | +2.52 | 24 Hz | −0.143 | −0.214 | −0.20 |
| Low-pass | −0.16 | +4.24 | +4.26 | 80 Hz | 0.000 | −0.071 | +0.60 |
| Adaptation | −15.81 | +1.42 | +2.52 | 24 Hz | −0.167 | −0.238 | −0.20 |
| Relay at 10 Hz | −22.32 | +3.90 | +4.22 | 24 Hz | −0.095 | −0.190 | −0.20 |
| Combined | −11.47 | +4.25 | +4.26 | 16 Hz | −0.071 | −0.143 | −0.40 |

The combined filters peak at the human group maximum of 16 Hz but rank the other conditions poorly. Excluding 80 Hz gives geometry ρ of +0.143 for the combination and +0.500 for low-pass alone. All nine unscaled models peak at 18 Hz in the four-condition comparison, where the observed maximum is 10 Hz and the 18 Hz mean is close behind. These Spearman correlations describe a handful of condition means. No individual prediction or statistical significance is implied.

### Which part of the filter matters?

The [filter implementation](../tools/temporal.py) applies steady-state transfer functions to all Fourier components of one cycle. Put s = 2πif with f in Hz. All DC gains are 1. The input is a signed current to the excitatory sigmoid. Some filters produce negative excursions. Clipping them as if they were physical light intensity would change the comparison.

- **Low-pass** uses two 10 ms stages, H = (1 + 0.010s)⁻². This tests a possible upstream bandwidth limit. Human [focal electroretinography](https://pubmed.ncbi.nlm.nih.gov/17898308/) also shows a strong fast response, so this simple filter is a poor account of the whole retina.
- **Adaptation** subtracts 75% of a 140 ms moving exponential average of the deviation from the mean. This upstream control differs from the earlier local adaptation of E.
- **Relay** uses z = 1 + 2s/(2πf₀), H = 4z/(z² + 3). Two equal-time-constant stages satisfy zR = 4P − 3C and zC = R, with R sent to the field. This damped feedback proxy has natural frequency f₀. It has no anatomical delay or feedback from the simulated sheet. The [human connectivity evidence](https://pmc.ncbi.nlm.nih.gov/articles/PMC11949548/) does not specify these coefficients. Varying f₀ from 8 through 12 Hz in 1 Hz steps leaves the 11 Hz growth negative in all five cases. These values test sensitivity and are not estimates from five people.
- **Combined** multiplies all three transfers with f₀ = 10 Hz. The time constants and gains are illustrative choices.

Two controls separate shape from strength. One restores the original standard deviation around the mean after filtering. The other keeps the original waveform and matches only the standard deviation of the filtered input. At 11 Hz the low-pass result changes from −0.16 to −13.68 with the original variation restored. Changing strength alone gives +1.06. Both shape and strength matter. The matched controls can require a large artificial gain at high frequencies.

The [RK4 solver](../tools/temporal_solver.rs) follows the uniform solution for two seconds, then integrates 152 nonzero spatial representatives over four more seconds. The score is the largest log singular value divided by four seconds. The [baseline solver](../tools/coupled_growth.py) independently verifies the eight original rates. We use at least 128 steps per period and approximately 1 ms or less, then double the step count. The 25 curves per dataset cover 300 frequency and model combinations. No sign changed with refinement. The largest absolute change was below 0.0011 per second. These finite-time rates describe local growth around one trajectory.

### Nonlinear and timing controls

The [nonlinear report](../reports/temporal-fields.json) covers 96 runs including the constant control, four starting seeds, two time resolutions and two sampling frequencies. The [independent Fourier implementation](../tools/temporal_fields.py) advances the feedback sum D₁a + D₂b directly with explicit midpoint steps. The test suite also verifies a short Euler trajectory against the browser implementation. Spatial SD is averaged over four quarter-cycle samples beginning at two seconds. Each seed must reach 0.001.

| Condition | 11 Hz sampling, mean SD | 40 Hz sampling, mean SD |
|---|---:|---:|
| Constant input | 0.22830 | 0.22829 |
| Original | <10⁻¹³ | 0.01980 |
| Low-pass | 0.00022 | 0.22811 |
| Adaptation | <10⁻¹³ | 0.01867 |
| Relay at 10 Hz | <10⁻¹³ | 0.22839 |
| Combined | <10⁻¹³ | 0.22824 |

The constant case has no flicker frequency. Only the time step and sample times change across its columns. All five modulated cases miss the resolution criterion at 11 Hz at both resolutions. The recorded fine-scale spectral fractions cannot support an image comparison there.

The [rhythm and waveform controls](../reports/temporal-controls.json) add six-second synthetic timing records. Each second has 300 ms of pulses at a nominal 10 Hz. We use the [existing gap generator](../tools/empirical.py), integrate fractional bins at 0.125 ms, smooth with a 1 ms Gaussian and evaluate the periodic six-second record at two resolutions. The corrected generator accumulates adjacent fractions within a bin. See the [earlier analysis](INDEPENDENT_CHECKS.md) for the effect of this correction.

- The 20-person regular, jittered and paired means are 58.95, 44.48 and 24.13. Only the low-pass condition ranks regular first, with growth +1.20, −3.57 and −1.58 per second respectively. It reverses the order of the irregular conditions. Four artificial sequences per irregular condition do not estimate the distribution of human trial histories.
- At 11 Hz, equal-mean sine and smoothed 50% square waves give different results depending on mean drive. The original model's square-minus-sine growth is +0.56 at mean 0.16321 and −4.92 at mean 0.4. The [paired questionnaire result](TEMPORAL_EVIDENCE.md) is inconclusive for geometry. The waveform parameters are assumptions. We could verify neither the experimental duty nor the relative mean luminance.

## How much orientation feedback is compatible with frequency selection?

The [drive study](DRIVE_SENSITIVITY.md) fixed orientation gain at 2 in the coupled arm and 0 in the E/I control. Of 219 settings, 32 showed finite-time growth at 11 Hz with gain 2. All 32 also grew at 40 Hz. Three settings with zero feedback showed selective 11 Hz growth in both the four-second and settled periodic comparisons. Starting instead with every one-period solution that met the **settled** criterion adds a fourth setting. There the 40 Hz transient grows before asymptotic decay.

The [gain scan](../reports/gain-window.json) holds each of the four drives fixed and tests 81 gains from 0 to 2 in steps of 0.025. The feedback vanishes in the spatially uniform solution, so each cycle can be reused across gains. The [calculation](../tools/gain_window.py) starts at E = I = 0.2 and checks the last eight cycle transitions and a further one-period return after 12 seconds. The largest defect is below 10⁻⁷. For constant input, the time used for this return is 100 ms. At each gain it computes the largest Floquet exponent over all 152 nonzero spatial representatives. The 128- and 256-step calculations give identical signs for all 1,296 comparisons and differ by less than 0.000010 per second.

| Pulse height | Tonic input | First growing gain at 40 Hz | At 80 Hz | At equal-mean constant input | Gains giving growth only at 11 Hz among these conditions |
|---|---:|---:|---:|---:|---|
| 0.450 | 0.050 | 0.650 | 0.450 | 0.200 | 0 through 0.175 |
| 0.350 | 0.075 | 0.300 | 0.200 | 0.050 | 0 and 0.025 |
| 0.375 | 0.075 | 0.200 | 0.050 | 0 | None |
| 0.400 | 0.075 | 0.075 | 0 | 0 | None |

These are grid values. No exact transition point is inferred. The first row has the widest interval. The [follow-up simulation](../tools/gain_field.py) selects its upper middle grid point, gain 0.1. The predicted exponents at 11, 40 and 80 Hz are +0.196, −0.924 and −0.592 per second. The constant control gives −0.137. The 11 Hz e-folding time is about 5.1 seconds. This is a new post hoc parameter choice with a different tonic input, pulse height and feedback. Selectivity at these conditions leaves the rest of the frequency curve unconstrained.

### Does this choice transfer?

The [transfer calculation](../tools/gain_transfer.py) uses the selected setting across both frequency grids with no further adjustment. The results are **post hoc**. The choice used the signs of growth at three frequencies and under steady input. We had already seen the questionnaire means. Comparing the rankings measures consistency with these data and is not an independent validation.

| Group measure | Original ρ | Weak feedback ρ | Observed peak | Weak feedback peak |
|---|---:|---:|---:|---:|
| Hewitt geometry | −0.143 | +0.714 | 16 Hz | 24 Hz |
| Hewitt detail | −0.214 | +0.667 | 16 Hz | 24 Hz |
| Amaya geometry | −0.200 | +0.800 | 10 Hz | 18 Hz |

The [four-second rates](../reports/gain-transfer.json) are +0.311, −0.701 and −0.376 per second at 11, 40 and 80 Hz. At the same mean, steady input gives **+0.071** on this short measure even though its asymptotic rate is **−0.137**. The finite-time score maximizes transient gain over initial directions. Asymptotic decay can coexist with a short increase. The Amaya pulse mean is higher, giving +2.342 for steady input. Neither comparison supports a uniquely flicker-driven mechanism.

For orientation gain g > 0, define r = √(g/2). Replacing tensor magnitude h by rh in the gain-2 solver evolves the transformed coordinates (E, I, rq). The transfer script transforms the propagator back to (E, I, q) before the singular value calculation. A separate direct integration checks this transformation at the leading 11 Hz mode. Doubling steps changes rates by less than 0.000051 per second and leaves all signs unchanged.

The [nonlinear check](../reports/gain-field.json) uses the [same seed and phase convention](../tools/gain_field.py) at two and six seconds. At 11 Hz, mean spatial SD rises from 0.000761 to 0.001542. One of four seeds clears 0.001 at two seconds and three of four clear it at six. At six seconds, means at 40 Hz, 80 Hz and constant input are 0.000004, 0.000026 and 0.000331. No seed clears the threshold in those controls at either time. Halving the time step leaves every threshold decision unchanged. These 32 simulations establish a separation in the sampled window, with no evidence of a resolved 11 Hz pattern for every start.

## What should guide model selection?

The [questionnaire reanalysis](../reports/temporal-observations.json) shows that the 16 Hz group peak is far clearer than individual peaks. In [independent EEG recordings](https://github.com/mnakanishi/12JFPM_SSVEP), a resonant curve fits the full series best but loses to a linear trend on held-out frequency bands. The [EEG study](PHYSIOLOGY.md) tests prediction in its own units. Assigning its fitted parameters directly to the retinal or relay filter would confuse whole-system scalp response with an upstream signal.

A stronger candidate should first separate steady illumination from modulated drive. Require it to predict temporal harmonics on held-out physiological data before testing geometric ratings, and to retain the observed suppression at high frequencies. The current model has no calibrated mapping from field activity to a participant's answer. The present results do not validate such a mapping.

## Reproduce

Use Python 3.11 or newer with NumPy, SciPy, Pillow and openpyxl, Rust with rustc on PATH and Node for the browser parity test. The temporal scripts consume only generated summaries. Original inputs for the separate questionnaire and EEG reports are described in the linked studies. Keep them under ignored private directories. Run from the repository root and compare the temporary outputs against the corresponding JSON in reports before replacing anything.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python tools/temporal.py --out "$env:TEMP/temporal.json"
python tools/temporal_controls.py --out "$env:TEMP/temporal-controls.json"
python tools/temporal_fields.py --out "$env:TEMP/temporal-fields.json"
python tools/temporal_observations.py --out "$env:TEMP/temporal-observations.json"
python tools/physiology.py --out "$env:TEMP/physiology.json"
python tools/drive_sensitivity.py --out "$env:TEMP/drive-sensitivity.json"
python tools/gain_window.py --out "$env:TEMP/gain-window.json"
python tools/gain_field.py --out "$env:TEMP/gain-field.json"
python tools/gain_transfer.py --out "$env:TEMP/gain-transfer.json"
python tools/portable_temporal.py "$env:TEMP/V1-temporal-comparison.html"
python -m unittest discover -s tools
powershell -ExecutionPolicy Bypass -File tools/verify.ps1
```

The [offline exporter](../tools/portable_temporal.py) embeds generated field samples and aggregate measures. It includes no participant records, article figures or raw EEG. The interactive page uses static plots and stills throughout.
