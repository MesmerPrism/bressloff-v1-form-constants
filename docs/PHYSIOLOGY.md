# Human EEG responses across flicker frequencies

The [local report](../reports/physiology.json) measures steady-state visual
evoked potentials (SSVEPs) from independent human recordings. It tests how
well four simple curves predict a group response at unobserved frequencies.
A straight line predicts held-out bands best in this experiment. A damped
oscillator fits the full series best, but its apparent resonance gives a
poor estimate of the response in a missing band.

This is an exploratory benchmark for temporal response. Scalp EEG does
not isolate retinal gain, a specific cortical population or perceived
patterns. These results do not calibrate the Rule, Bressloff or driven
field models. This report has no public asset mapping.

## Data and reproduction

[Nakanishi, Wang, Wang and Jung (2015)](https://doi.org/10.1371/journal.pone.0140703)
recorded occipital EEG while ten participants attended one target in an
array of twelve simultaneous flickering targets. Each target had a fixed
location, frequency and phase. Fifteen blocks per person gave 1,800
four-second trials. We use the [authors' archived EEG and target
order](https://github.com/mnakanishi/12JFPM_SSVEP/tree/2d4e281a430b4676f75c9270db839e963f172da5)
and perform a fresh spectral analysis. The paper's own endpoint was
target classification.

With Python 3.10+, NumPy and SciPy, run from the project root.

```powershell
python tools/test_physiology.py
python tools/physiology.py --download --out "$env:TEMP/physiology.json"
Get-FileHash "$env:TEMP/physiology.json", "reports/physiology.json"
```

The optional `--download` flag fetches missing files from the pinned
author repository, about 154 MB total. The script checks the SHA-256
digest of every file. Subsequent runs work offline without the flag.
EEG files remain in the ignored `private/empirical/nakanishi` directory.
The tracked report contains derived group measures and model results.
Numerical library differences can change the final digits.

## Measurement

The [dataset documentation](https://github.com/mnakanishi/12JFPM_SSVEP/blob/2d4e281a430b4676f75c9270db839e963f172da5/README.md)
specifies the nonmonotone target order, stimulus onset at sample 39
(one-based), 256 Hz sampling and an EEG array of 12 targets by 8 channels
by 1,114 samples by 15 trials. Only the `eeg` variable is read.
Following the latency choice in the [paper's experimental
methods](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0140703),
we offset onset by 35 samples (135 ms rounded to the nearest sample).
The primary four-second window therefore includes about 137 ms after
flicker offset. A sensitivity analysis starts at stimulus onset instead.
We apply no further filtering or artifact rejection.

For each participant and attended target we average the fifteen trials
in time, preserving phase-locked activity. For each channel we then
compute the Fourier magnitude at each of the twelve target frequencies,
scaled by 2/1024 for sinusoidal peak amplitude. All frequencies fall
exactly on 0.25 Hz bins over four seconds. We average these magnitudes
over electrodes, then give each participant equal weight. The report
keeps the original EEG amplitude units because the dataset README does
not establish a voltage conversion. Standard errors use the ten
participant means.

The primary series is the diagonal of the attended-target by frequency
matrix after sorting by frequency. At each frequency the control averages
the other eleven attended-target rows. All targets continued to flicker,
so this comparison includes effects of gaze and attention. It does not
estimate a no-stimulus noise floor.

The primary mean over frequencies is **2.345** when the corresponding
target was attended and **0.479** when another target was attended.
All ten participants had larger attended means. The largest sampled
group amplitude was 3.094 at **10.25 Hz**. The onset-aligned analysis
also peaks there, with mean amplitudes 2.346 and 0.502 across frequencies.

## Frequency prediction

Each fold fits unweighted least squares to eight frequencies. Interleaved
folds withhold every third frequency, cycling through all three offsets.
Blocked folds withhold four contiguous frequencies at a time, so two
folds extrapolate to an edge of the range. Every frequency is predicted
once per scheme. The joint check fits each interleaved fold to the other
nine participants and scores the held participant at the four unseen
frequencies. It uses no participant-specific rescaling.

| Curve | Fit on all 12 | Interleaved | Blocked | Held participant and frequencies |
| --- | ---: | ---: | ---: | ---: |
| Constant | 0.405 | 0.405 | 0.561 | 1.442 |
| Linear trend | 0.241 | 0.259 | 0.253 | 1.416 |
| Single pole | 0.252 | 0.280 | 0.281 | 1.417 |
| Damped oscillator | 0.222 | 0.300 | 0.487 | 1.424 |

Entries are root mean squared errors in archive amplitude units.
The first column measures fit on the training data. The joint check
compares predictions to individuals and naturally includes participant
variation absent from the group-mean scores.

The two simple benchmarks use a constant and an affine trend in Hz.
The single-pole magnitude is `G / sqrt(1 + (f/fc)²)`. The oscillator
magnitude is `G / sqrt((1 − (f/f0)²)² + (f/(Q f0))²)`. We solve for
G analytically at each candidate shape, searching 201 logarithmically
spaced cutoffs from 1 to 100 Hz, 0.1 Hz increments in natural frequency
from 6 to 20 Hz and 0.25 increments in quality factor from 0.5 to 10.
All parameters are refit on each training fold.

On all frequencies the fitted cutoff is 4.57 Hz, below the measurement
band. The oscillator's natural frequency is 11.6 Hz and Q is 1.25.
Natural frequency and the measured peak have different definitions.
Q ranges from 0.5 to 2.5 across the primary blocked fits, hitting the
lower search boundary once. In the onset sensitivity analysis the
oscillator narrowly beats the line for interleaved frequencies (0.292
versus 0.296), but loses for blocked bands (0.627 versus 0.287).

The narrow frequency range, fixed spatial arrangement and phase coding
limit interpretation. Holding out a frequency also holds out a particular
target. The data support a frequency-tagged EEG response in this task,
with limited evidence for a specific transfer function. They cannot
establish an intrinsic resonance or predict responses to diffuse
flicker outside 9.25–14.75 Hz.
