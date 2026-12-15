# Paired field laboratory

12 December 2026 · [Analysis protocol](COUPLED_PROTOCOL.md) · [Benchmark](../reports/coupled-benchmark.json) · [Live lab](../viewer/field.html)

## Main result

Adding the tested orientation feedback changes the stability of some modes at 40 and 80 Hz. It does **not** sustain the 11 Hz patterns needed to explain the human image comparison. Extrapolating the rendered appearance at 18 Hz to all frequencies would be misleading.

The benchmark covers 240 nonlinear runs and 960 sampled frames. It uses the two primary fields plus seven separate exploratory variants, four initial states, four common frequencies and additional sweep and time-resolution checks. All 11 primary and secondary comparisons, counting the two time resolutions separately, missed the spatial resolution criterion in at least one of the two test conditions. Weak fields can still have a mathematical spectrum. The decision rule excludes them from perceptual interpretation.

### New image measurement

The [2026 research update](FLICKER_RESEARCH_2026.md) had already measured contrast and orientation on the two [image-recreation datasets](https://osf.io/md4bs/). We fixed a different measurement before its first computation on these files. The [forward driver](../tools/coupled_runs.cjs) contains no questionnaire or reconstruction import. The [analysis](../tools/coupled_benchmark.py) checks the source hashes, saves a complete prediction file and then opens the two observation archives. This is a new observable on previously studied data. It is not a blind replication or an externally registered trial.

Values are the percentage of spatial power at 12–32 cycles across the image relative to 2–32. Differences use percentage points. The 95% intervals resample paired participants 10,000 times with a fixed seed.

| Tool | 11 Hz | 40 Hz | 80 Hz control | 11 minus 40 | 95% interval |
|---|---:|---:|---:|---:|---:|
| Freehand, n = 55 | 59.01 | 58.79 | 33.23 | +0.22 | −4.57 to +4.95 |
| Generative, n = 54 | 47.58 | 29.46 | 1.88 | +18.12 | +10.22 to +26.29 |

Using 16 cycles as the lower cutoff gives +0.43 points for freehand and +12.10 for the generative tool. The former interval includes zero and the latter remains positive. Interface constraints, intensity normalization, flat drawings, spatial scale and reporting style may all affect these measures. The 11/40 orientation shift in the earlier analysis concerns a different property.

## Model specification

The [shared browser and Node implementation](../viewer/coupled-core.js) uses the [Rule et al.](https://doi.org/10.1371/journal.pcbi.1002158) E/I structure and a reduced orientation representation motivated by [Bressloff et al.](https://doi.org/10.1098/rstb.2000.0769). No published paper is claimed to specify this hybrid. It is separate from the Rust implementations. The two angular components are a truncation of the orientation distribution to the second harmonic. They are not a full bank of hypercolumns.

Let Ē and Ī denote normalized periodic Gaussian averages of E and I. The sample kernels are proportional to exp(−(x/σ)²) truncated to ±3σ with σ = 2 or 5 cells. With time in milliseconds, sigmoid S, stimulus P and no auxiliary perturbation the equations are

```text
10 dE/dt = −E + S(10 Ē − 8.5 Ī − 2 + P + g(D₁a + D₂b))
20 dI/dt = −I + S(12 Ē − 3 Ī − 3.5)
12 da/dt = −a + D₁ Ē
12 db/dt = −b + D₂ Ē
P(t) = 0.8 S(50 (sin(2π f t / 1000) − 0.8))
```

D₁ is the difference of centered second derivatives in x and y. D₂ is twice the mixed derivative. Both use a two-cell spacing. The control omits the orientation channels. The coupled model uses g = 2. A zero-gain regression test checks exact recovery. A seed fixes the initial perturbations in both arms. Display projection samples a single angular period and uses log radius divided by 2π in the other dimension, with bilinear interpolation and a central floor at 0.02 radius. This is an illustrative projection with no visual-degree calibration.

The optional modifications each start from the coupled model.

| Setting | Change | Limitation |
|---|---|---|
| Adaptation | Low-pass E − 0.2 with 140 ms time constant and subtract 1.6 times that term | No sensory adaptation fit |
| Delayed relay | Return spatial mean E − 0.2 after 24 ms with 18 ms filtering and gain 1.4 | A scalar feedback control, without thalamic anatomy |
| Reflecting edges | Mirror kernel and derivative samples at the sheet boundaries | A finite square, without measured V1 geometry |
| Pinwheel | Project the pair of derivative responses onto a periodic preferred axis and reinforce it by 0.8 | Prescribed orientation map |
| Variable time constants | Change both E and I time scales by one seeded factor between 0.8 and 1.2 | No inference about individual people |
| Opponent | Use a 30 ms filtered difference between two sigmoids receiving ±0.3 times the stimulus on top of the common drive | No wavelength or color perception model |
| Context | Filter the broad inhibitory average minus 0.2 over 80 ms and feed it back with gain 1.5 | A reduced contextual layer without semantic representation |

### Resolution and stability

At the 1 ms preview step, mean coupled spatial SD at 40 Hz is 0.00075. At 0.5 ms it rises to 0.02887. The 80 Hz result changes from 0.00061 to 0.21635. The pulse is narrow and time discretization matters. Two additional seeds-matched runs per frequency at 0.25 and 0.125 ms give mean 40 Hz values 0.02052 and 0.01844 and 80 Hz values 0.21942 and 0.21945. The 11 Hz response remains below 10⁻¹³ at both finer resolutions. These checks do not certify every setting available in the live lab.

The [independent growth calculation](../tools/coupled_growth.py) integrates the homogeneous trajectory and exact linearized spatial blocks with RK4. For wave vector (x,y) in radians per cell the two derivative symbols are (cos(2x) − cos(2y))/2 and −sin(2x)sin(2y)/2. Rotate the angular variables into the direction of this vector and its orthogonal complement. The latter decays independently at −1/12 per ms. For each of 152 nonzero symmetry representatives the remaining 3 × 3 block, or 2 × 2 control, evolves over four seconds following two seconds of warm-up. Divide the log of the largest singular value by the measurement time. These finite-time rates test small perturbations around a particular trajectory and do not rule out distant nonlinear solutions.

| Frequency | Control, s⁻¹ | Coupled, s⁻¹ | Interpretation |
|---|---:|---:|---|
| 11 Hz | −16.06 | −16.00 | Strong decay in both arms |
| 18 Hz | +4.58 | +4.61 | Growth in both arms |
| 40 Hz | −1.96 | +1.44 | Feedback changes the sign |
| 80 Hz | −0.80 | +2.52 | Feedback changes the sign |

The sign at 11 Hz argues against simply extending a small-noise simulation to obtain a pattern. The highest-frequency cases show why the live preview alone is insufficient evidence.

### Laboratory questionnaire

The [six-dimensional questionnaire](https://doi.org/10.1098/rsos.260647) has
a [public data release](https://osf.io/2np9g/) and [analysis tools](https://github.com/trevorhewitt/VHQ_tools).
The [reanalysis](../tools/vhq.py) uses the Experiment 2 light conditions,
following the frequency mapping and exclusions in the authors' notebook.
The [report](../reports/vhq-growth.json) contains all six group dimensions,
with and without exclusions. Only geometry and detail were compared with
growth rates. No participants were matched across datasets.

| Frequency, Hz | 2.5 | 5 | 8 | 11 | 16 | 24 | 40 | 80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Geometry, n = 51 | 2.30 | 3.35 | 4.04 | 4.18 | 4.43 | 4.14 | 3.79 | 1.31 |
| Detail, n = 51 | 1.59 | 2.18 | 2.88 | 3.00 | 3.21 | 2.71 | 2.37 | 1.24 |
| Control growth, s⁻¹ | −4.54 | −4.34 | 0.66 | −16.06 | 0.31 | 8.29 | −1.96 | −0.80 |
| Coupled growth, s⁻¹ | −4.45 | −4.24 | 0.70 | −16.00 | 0.34 | 8.29 | 1.44 | 2.52 |

Across these eight conditions geometry and detail peak at 16 Hz, while
both model growth rates peak at 24 Hz. Rank correlations for geometry are
+0.24 for the control and −0.14 for the coupled field. For detail they are
+0.21 and −0.21 respectively. This exploratory comparison does not support
an improvement with coupling. With just eight frequency means and different
drive conventions, ranks are descriptive. A rating is a subjective report
and a linear instability is a local model property.

The 11 minus 40 Hz geometry difference is +0.39 on the recorded 1–5 scale
(paired bootstrap 95% interval +0.03 to +0.77). For detail it is +0.63
(+0.35 to +0.93). Including all 55 participants preserves the sign in
both cases. The agreement in direction with generative image detail is
interesting, but there is no corresponding strong freehand result.

## Related checks

- [Rule continuation](RULE_CONTINUATION.md) follows six periodic branches, including unstable segments and six folds, and evaluates 6,664 parameter pairs per domain. The full grids are linear stability tests. Nonlinear runs sample selected points.
- [Bressloff refinement](BRESSLOFF_REFINEMENT.md) improves spectral agreement in all 12 contour panels but decreases average foreground Dice. In a specified tanh field the fifth-order term favors a zero hexagon. An alternative monotone transfer law reverses the selection. The published branch cannot be inferred from just the linear and cubic terms.
- [Driven-field investigation](DRIVEN_RESOLUTION.md) resolves multiple Bolelli high-gain cycles through shooting and spatial continuation. It narrows the Nicks discrepancy using contraction of solution differences. The original implementation and movie remain unavailable.
- [NeuralField audit](NEURALFIELD_INVENTORY.md) distinguishes the teaching demo from later stripe and migration experiments. The lab uses original code. No third-party shader code or preset payload is embedded.
- [Human evidence](INDEPENDENT_CHECKS.md) covers matched-duty timing, annulus motion and the published mouse resonance peaks. Those observables remain separate. The [Grove drawing study](https://doi.org/10.64898/2026.02.18.705710) names concentric squares, crosses and hyperbolic motifs. None is a named family among the 16 generated presets. This catalogue gap alone says nothing about the frequency of these motifs or their absence from all possible model solutions.

## Reproduction and data boundaries

Use Node and Python 3.11+ with NumPy, SciPy and Pillow. Use the original two archives from the [recreation analysis](FLICKER_RESEARCH_2026.md). Run from the repository root. The intermediate frame stream is roughly 180 MiB. The simulation computes on CPU, while display uses WebGL 2 with a Canvas fallback.

```powershell
node tools/coupled_runs.cjs | Set-Content -Encoding ascii private/empirical/forward.ndjson
python tools/coupled_benchmark.py --out "$env:TEMP/coupled-benchmark.json"
node tools/coupled_refinement.cjs "$env:TEMP/coupled-refinement.json"
python tools/coupled_growth.py --out "$env:TEMP/coupled-growth.json"
python tools/vhq.py --out "$env:TEMP/vhq-growth.json"
python tools/laboratory.py
python tools/portable_lab.py "$env:TEMP/V1-field-laboratory.html"
python -m unittest discover -s tools
powershell -ExecutionPolicy Bypass -File tools/verify.ps1
```

The questionnaire step expects `df_vhq_lab_dims.csv` and `df_vhq_lab_dims_excluded.csv` from the study's tables_data directory under ignored private/empirical. It uses the checked growth report. Compare temporary files before updating any reference outputs.

The [benchmark](../reports/coupled-benchmark.json), [time refinement](../reports/coupled-refinement.json), [questionnaire](../reports/vhq-growth.json) and [growth report](../reports/coupled-growth.json) remain local research outputs. The [portable registry](../viewer/laboratory.json) contains the public summary, citations, generated binary masks and selected numerical measurements. Regenerate it first with `python tools/laboratory.py --out "$env:TEMP/laboratory.json"` and compare against the existing copy. The website mirrors this file plus field.html, field.css, field.js, coupled-core.js and field-renderer.js under assets/bressloff-v1/laboratory. The verification wrapper checks all six hashes. Do not copy raw data, archives or reference images.
