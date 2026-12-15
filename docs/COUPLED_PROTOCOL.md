# Coupled field comparison protocol · v1

Frozen before computing the new spectral observable on 12 December 2026. This is a local analysis plan, without external preregistration. The 11, 40 and 80 Hz contrasts, flat rates and radial orientation results are already known. No split of these same participants will constitute a new cohort.

## Question and decision

Does adding orientation-selective recurrence to an excitatory/inhibitory field improve the predicted direction of change in image structure between 11 and 40 Hz? The new measurement is the proportion of spatial power at 12–32 cycles per image among components at 2–32 cycles per image. Subtract the weighted mean and apply a separable Hann window. A constant image receives zero. Repeat with a 16-cycle cutoff as a sensitivity check. Measure images in their native square grids. Report the mean paired difference (11 minus 40), its standard error and a participant-resampled 95% interval separately for freehand and generative reconstructions. The 80 Hz condition is descriptive.

Freeze the forward predictions without access to the spectral measurements. Use the same operation on a 192-square log-polar projection of each generated field. Measure signed orientation, contrast and fine power. Compute four seeds, grouped within seed across frequencies, averaging four evenly spaced phases of the final cycle. Report the effect of halving the time step. Avoid interpreting normalized structure when time-averaged spatial standard deviation is below 0.001 in either tested condition. A directional match requires two resolved model outputs and both observed paired intervals excluding zero with the same sign as the model. Compare to the uncoupled control. Report contrary results. Do not select among parameter variants by agreement with this target.

## Simulation

Use a 32 × 32 cortical sheet, 1 ms explicit Euler steps, initial E and I near 0.2 with independent uniform perturbations of half-width 0.015. Seeds 1–4. Simulate for two seconds before the measured cycle. Use effective excitatory drive 0.8 with the smooth Rule pulse, no inhibitory drive, fixed normalized separable Gaussian widths 2 and 5 cells, thresholds 2 and 3.5, time constants 10 and 20 ms, and weights 10, −8.5, 12, −3.

Primary comparison is periodic uncoupled against periodic coupled. Use two real coefficients of the second angular harmonic with a 12 ms time constant, an anisotropic centered second derivative of the excitatory average and reciprocal gain 2. Explore adaptation, delayed relay, finite reflecting boundaries, pinwheel preference, parameter variation, an opponent channel and a slower contextual layer as separate perturbations of the coupled model. Their coefficients are illustrative. No fitted individual or physiological parameters. Apply no tuning after measuring the observations. These exploratory controls have no role in selecting the primary comparison.

## Scope

This reduced hybrid is a distinct hypothesis. The original Rust Rule and Bressloff implementations remain reference points. Neither stimulus waveforms nor subjective intensity scales are assumed interchangeable across experiments. Periodic fields, a static geometric projection and drawings cannot resolve clinical safety, semantic content or individual experience.
