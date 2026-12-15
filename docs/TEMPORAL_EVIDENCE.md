# What the temporal response must explain

Reviewed 2026-12-12 · [Paired observations](../reports/temporal-observations.json) · [Current model and questionnaire comparison](COUPLED_LAB.md)

The coupled field loses small spatial perturbations at 11 Hz and amplifies them at 80 Hz. Human participants report substantial geometry at 11 Hz and little at 80 Hz. In the [matched filter tests](TEMPORAL.md), attenuating fast modulation left a steady drive that supported patterns. The response to the drive, the growth of spatial modes and the reports need separate tests.

## What the Hewitt observations constrain

The [6D-VHQ study](https://doi.org/10.1098/rsos.260647) includes eight square-wave frequencies and a sine condition at 11 Hz. The [preregistration](https://aspredicted.org/w6mz-yz4g.pdf) predicted higher geometric content with the square wave. The [authors’ preprint, section 4](https://doi.org/10.31234/osf.io/qv5hz_v1) reports an inconclusive paired test, p = 0.585. I could verify the waveform labels in the [analysis materials](https://osf.io/2np9g/). The preregistration, preprint and [supplement](https://doi.org/10.6084/m9.figshare.33058577) did not establish the square duty cycle or the calibrated mean luminance of the sine wave. Equal means and 50% duty would be simulation assumptions.

The [new calculation](../tools/temporal_observations.py) uses the same release and exclusions as the [growth comparison](../reports/vhq-growth.json). The contrasts below are differences on a 1–5 scale. Intervals are participant-bootstrap percentiles for each difference, without a multiple-testing adjustment.

| Included sample, n = 51 | Geometry | Detail |
|---|---:|---:|
| 11 Hz square minus sine, mean [95% interval] | +0.098 [−0.248, +0.451] | +0.477 [+0.111, +0.830] |
| Square higher / tied / lower | 18 / 16 / 17 | 29 / 8 / 14 |
| 11 Hz square higher / tied / lower than 40 Hz | 27 / 9 / 15 | 32 / 10 / 9 |
| 11 Hz square higher / tied / lower than 80 Hz | 48 / 1 / 2 | 44 / 5 / 2 |
| 16 Hz sole maximum / among maxima across eight square conditions | 5 / 34 | 13 / 23 |
| People with multiple maxima | 35 | 22 |
| Bootstrap weight of 16 Hz as the group maximum | 91.34% | 86.46% |

With all 55 participants the waveform differences are +0.048 for geometry and +0.533 for detail. The detail result is exploratory. The difference between dimensions would require its own test. The group maximum is relatively stable on the sampled grid, but tied scores and coarse spacing preclude precise individual resonance estimates. The separate [Hewitt et al. image task](https://doi.org/10.31234/osf.io/2gtsy_v1) compares 11, 40 and 80 Hz. Its [image statistics](../reports/recreation-checks.json) cannot locate a peak at 16 Hz or identify the same individuals.

## Measurements that distinguish explanations

| Evidence | Quantitative constraint | Useful comparison |
|---|---|---|
| [Human focal electroretinography](https://pubmed.ncbi.nlm.nih.gov/17898308/) | In 13 young controls the macular fundamental peaked at 41 Hz with a minimum at 8 Hz. The second harmonic peaked at stimulus frequencies of 5.7–8 Hz. | A fixed low-pass filter alone cannot reproduce those two curves. Preserve a measurable fast response. Focal ERG mixes retinal sources and is an imperfect proxy for ganglion output. |
| [Patterson Gentile et al., 2024](https://doi.org/10.1523/JNEUROSCI.1395-23.2024) · [processed human fMRI data](https://github.com/gkaguirrelab/Patterson_2024_JNeurosci/tree/main/data) | Three participants, wide-field 2–64 Hz. Additional low-pass filtering between lateral geniculate nucleus (LGN) and V1. Preferred frequencies rise again beyond V1. Achromatic and chromatic responses differ. | Fit relative regional amplitude curves from the [per-acquisition response estimates](https://github.com/gkaguirrelab/Patterson_2024_JNeurosci). BOLD data cannot identify a millisecond delay. |
| [Gu et al., 2024, Figs. 5 and 8](https://doi.org/10.1038/s41597-024-03023-7) · [EEG data](https://doi.org/10.6084/m9.figshare.c.6752910.v1) · [code](https://doi.org/10.6084/m9.figshare.23641092) | Thirty people, 64 channels, 1–60 Hz in 1-Hz steps, two modulation depths. Amplitude peaks near 12 and 22 Hz. At 8 Hz low depth the second harmonic exceeds the fundamental. | Compare phase-locked temporal amplitudes and harmonic ratios across held-out participants and depths. Comfort and flicker ratings are separate endpoints. The highest drive frequency was 60 Hz even though harmonics reach 80 Hz. |
| [Pearson et al., 2016, Figs. 1E and 2E–F](https://doi.org/10.7554/eLife.17072) | For 20 observers asynchronous stimulation of the two eyes gave higher effective contrast at 2.5 Hz and lower at 21.3 Hz, interaction p = 0.011. Motion dominance durations increased over successive 30 s windows and reset at a different location. | Test binocular phase reversal after pooling. Independent monocular magnitude estimates lose this information. Test retinotopic adaptation with a motion readout and a location change. A global fatigue term cannot encode the reset. |
| [Amaya, Hewitt et al., 2023](https://doi.org/10.1371/journal.pone.0284271) · [ratings](https://osf.io/5d29g/) | Simple visual hallucination ratings ordered rhythmic > normally jittered > arrhythmic pairs. Partial η² was 0.19 for rhythmicity and 0.09 for its interaction with frequency. | Replay the matched timing conditions computationally. Mean rate alone misses this ordering. Compare timing effects after upstream filtering, which also changes fluctuation power. |
| [Amaya et al., 2025, Fig. 2](https://doi.org/10.1162/netn_a_00417) · [unthresholded activation maps](https://neurovault.org/collections/FEKKFQRX/) | In 20 people, regular versus irregular 10 Hz increased ventroanterior thalamus–higher visual connectivity. Ratings predicted ventroanterior–VO1 connectivity with adjusted R² = 0.51. The analogous peak activation associations failed correction. | Compare regional covariation as well as mean activation. The association does not establish feedback direction or a delay. A scalar return from mean cortical E lacks these anatomical distinctions. |
| [Schwenk et al., 2026, Table 1](https://doi.org/10.1016/j.isci.2026.117311) · [materials](https://osf.io/25axj/) | The authors used marmoset recordings and explored a human oscillatory regime with 25 ms retinal input delay, 28 ms thalamocortical delay and 110 s⁻¹ cortical damping. | Test whether an impulse produces a decaying 7–13 Hz component after the initial response. These are modeling choices. They do not validate the current 24 ms scalar delay, and other recurrent circuits could produce an echo. |
| [Mauro et al., 2015](https://doi.org/10.1523/JNEUROSCI.0390-15.2015) | Eight observers had mean peak frequencies of 9.2 ± 2.7 Hz for radial patterns and 15.1 ± 2.0 Hz for spirals (SD across people). | Score the within-person order of shape-specific peaks independently of the overall geometry maximum. [Imagery capacity also predicts reported content](https://doi.org/10.1093/nc/niag016), so semantic variation is a poor target for an E/I time constant. |

## How to test the alternatives

1. Freeze a temporal readout such as the fundamental and second harmonic of spatially averaged excitation. Compare unfiltered, feedforward and delayed arms at the same numerical resolution, mean drive and contrast. Test the square and sine waves at both matched fundamental amplitude and matched RMS contrast as separate sensitivity checks. A pure delay of a single periodic input changes only the time origin after transients. Frequency selection needs an amplitude-changing mechanism or an interacting pathway.
2. Compare history dependence at matched current input. A stationary linear filter predicts a fixed impulse response. A delayed loop can produce ringing. Local adaptation predicts different responses for previously active versus fresh sites. The existing 140 ms adaptation term alone has no measured link to minute-scale motion dominance. A model without binocular or motion states cannot adjudicate those endpoints.
3. Keep participant profiles intact. Estimate physiological parameters on one split and score held-out frequencies, waveforms and people before looking at questionnaire ranks. Report ties, flat profiles and dispersion. The independent EEG and fMRI cohorts cannot be joined to the questionnaire by person. A single group frequency sweep cannot infer a distribution of neural time constants.

## Reproduce the observation summary

Use the two [laboratory dimension tables](https://osf.io/2np9g/) with the [existing input arrangement](COUPLED_LAB.md). Codes 0–7 identify the ordered square conditions, A the 11 Hz sine and B/C image checks. The script verifies input hashes and prior means. It resamples whole participants 10,000 times with seed 20261212. For each draw, divide one unit equally among tied group maxima. These weights describe resampling variability over the tested frequencies. They give no probability for a particular person’s optimum.

```powershell
python tools/temporal_observations.py --out reports/temporal-observations.json
python -m unittest discover -s tools -p test_temporal_observations.py
```

This targeted review covers primary records and public releases located through journal, PubMed, repository and author searches. Only the paired questionnaire summaries above are new calculations. Physiological benchmarks are published findings with different stimuli, fields of view and endpoints.
