# Independent checks on the Rule model

The strongest evidence for the Figure 8 spatial units comes from its
amplitude-dependent tangencies. At 22 points in [Figure 8D](https://doi.org/10.1371/journal.pcbi.1002158.g008),
wave numbers measured per excitatory kernel width have RMS discrepancy
0.00190. The earlier scale gives 0.05007 on the same points. A separate
issue is how plotted stimulus amplitude enters the equations. Treating every
panel as a plot of the same drive leads to conflicting results.

The [numeric report](../reports/rule-independent-validation.json) stays in
this repository. These checks use independent solvers and do not change a
Rust preset, the website or the original [Figure 8C report](../reports/rule-2011-figure8.json).

## Reproduce the checks

Run from the repository root with Python, NumPy 2 and SciPy installed.
The [driver](../tools/rule_validation.py) uses the existing
[periodic shooting routines](../tools/rule_crosscheck.py) for starting
values. It needs no cached paper images or Rust executable.

```powershell
python -m unittest discover -s tools -p "test_rule_validation.py"
python tools/rule_validation.py --out "$env:TEMP\rule-independent-validation.json"
Get-FileHash "$env:TEMP\rule-independent-validation.json", reports/rule-independent-validation.json
```

Different numerical libraries may produce roundoff differences in eigenvalues,
residuals and phase. Compare cyclic traces up to period shifts and exchange
of the two identical units. Use the actual root and closure residuals to
assess numerical differences.

## Spatial units and the Figure 8D holdout

The [published equations](https://journals.plos.org/ploscompbiol/article/file?id=10.1371/journal.pcbi.1002158&type=printable)
specify a spatial Gaussian proportional to `exp(−x²/σ²)` and angular wave
number `2π k/L`. Its normalized Fourier transform is
`exp(−σ² q²/4)`. Write the spatial coordinate in units of excitatory width.
For a lattice with `N` sites and excitatory width `s` cells, the domain then
spans `N/s` widths, giving

```text
β = 2π k s/N
G_e = exp(−β²/4)
G_i = exp(−(2.5 β)²/4)
```

Here `s = 2` and `N = 32`, so one cycle maps to `4π/32 = 0.39269908`.
This is a unit conversion for the specified grid. It is not a universal
constant. The paper's scalar Gaussian transform contains the divisor four,
but the displayed interaction matrix underneath omits it. The transform
above follows directly from the stated spatial kernel. A separate test
compares it with a discrete Fourier sum.

We fixed this conversion using the kernel and kept panel D out of the
Figure 8C fit. We then solved four equations for the two initial rates,
the effective stimulus drive and the critical wave number at a given
forcing period. Two equations close the orbit. With `M` the one-period
monodromy matrix and `s₀ = ±1`, the other two set
`det(M − s₀ I)` and its β derivative to zero. The derivative evolves with
the tangent matrix under adaptive DOP853 integration. Continuation uses
nearby corrected solutions, never panel-D coordinates. The two starting
drives are 0.4 and 1.15 at 55 and 120 ms.

We sampled 11 vertical sections in panel D. Within each section the two
heights per curve color are sorted independently. This tests each curve
envelope and does not infer a color-to-color pairing through intersections.
The numeric targets are rounded centerline readings from the published axes.
Line thickness limits precision to roughly a few hundredths. The results
do not establish subpixel source accuracy or agreement at the folds.

| Wave-number units | RMS over 22 heights |
|---|---:|
| Radians per cell | 0.27878 |
| Legacy multiplier 0.42868452 | 0.05007 |
| Radians per excitatory kernel width | 0.00190 |

## Which amplitude enters the model?

Equations 1–2 contain `g_e S(t)`. The methods define `S(t) = A H(t)`,
and the [feed-forward inhibition section](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1002158)
sets `g_e = A` and `g_i = q A`. Read together they give effective drives
`D = A²` and `qD`. The current Rust amplitude argument directly specifies
`D`. This distinction also applies to the smooth step used here.

The discrepancy in panel D prompted the amplitude check, so the amplitude
interpretation is a post hoc comparison there. We checked it separately
in [Figure 9](https://doi.org/10.1371/journal.pcbi.1002158.g009) by continuing
the tangencies in steps of 0.05 in inhibitory fraction at fixed periods of
50 and 120 ms. Compare with the four published fractions from 0 to 0.6.

| Plotted quantity | Figure 8D amplitude RMS | Figure 9 amplitude RMS |
|---|---:|---:|
| Effective drive D | 0.21603 | 0.20637 |
| Amplitude √D | 0.00197 | 0.00950 |

At 50 ms, the critical amplitude interval contracts from approximately
0.543–1.238 to 0.701–1.052 as inhibition increases from 0 to 0.6.
At 120 ms, both boundaries move upward from 0.596–0.993 to 0.973–1.256.
These are local sections, not integrated instability areas.

**Keep panels A–C separate.** At 60 ms the 32-cell independent check finds
the two −1 crossings at β about 0.446 and 0.733 when D is 0.6. At 110 ms
it finds the +1 crossings at 0.482 and 0.598. Setting D to 0.36 eliminates
both 110 ms crossings, contrary to panel B. The 0.6 setting in the
existing Figure 8C calculation remains a defensible effective drive.

## Figure 7 and the four-state return map

The [reduced system](https://doi.org/10.1371/journal.pcbi.1002158.g007)
has two E/I units. A fraction 0.05 of the excitatory input and 0.3 of the
inhibitory input comes from the opposite unit. The shooting calculation
separates the synchronous T orbit into symmetric and antisymmetric
perturbations. Where that orbit loses stability, an asymmetric start
provides a second shooting seed after 80 periods. The report stores the two
excitatory traces at 128 samples per period, the maximum difference between
units and the spectral radius over the full response period.

| Period (ms) | Synchronous orbit radius | Response period | Response radius | Peak difference |
|---|---:|---|---:|---:|
| 36 | 1.103 | 4T | 0.560 | 0.183 |
| 65 | 1.120 | 2T | 0.591 | 0.205 |
| 94 | 1.161 | 2T | 0.337 | 0.125 |
| 150 | 1.281 | T | 0.606 | 0.288 |
| 250 | 0.849 | T | 0.849 | 0.000 |

Using D = 0.65² yields the four illustrated response types, including
unequal peaks (0.586 and 0.353) at 150 ms. In the D = 0.65 control the
synchronous orbit stays locally stable at 65, 94 and 150 ms. The procedure
accepts a locally stable symmetric solution without excluding coexisting
branches. It samples stable and unstable solutions at selected periods
and does not continue the complete bifurcation diagram.

## Figure 10 and the hexagonal triad

The [coefficient calculation](../tools/rule_validation_hex.py) evaluates
the low-drive tangency at each of two selected periods on a hexagonal
torus. Its Fourier coordinates have squared radius `m² + n² − mn`.
The six fundamental modes have radius one. The seven-point grid in each
coordinate represents all harmonics through cubic order. We integrate
Taylor coefficients of the stroboscopic map by evolving the linear,
quadratic and cubic perturbations with the homogeneous solution.

The critical right eigenvector has unit norm and positive excitatory
component. Its left eigenvector pairs to one. The graph correction
`(I − M)h = B − P B` removes nonresonant quadratic responses. Here P
projects onto the critical shell for multiplier +1, and is zero for −1.
The map uses a unit complex Fourier amplitude per mode, with its conjugate
at negative frequency. A stripe and a two-mode input separate self and
cross cubic terms. We factor out the multiplier sign and use
`a conj(z₂ z₃) − b z₁ |z₁|² − c z₁ (|z₂|² + |z₃|²)` for the nonlinear
part of the first component. The values are per return, with no division
by physical time.

| Period (ms) | Critical sign | a | b | c |
|---|---:|---:|---:|---:|
| 55 | −1 | 0 | −286.648 | −1.155 |
| 110 | +1 | 1.407 | −52.727 | 29.210 |

The quadratic term drops out at the period-doubling onset. The negative
self-cubic coefficients do **not** satisfy the illustrative assumption
`c > b > 0` in [Figure 10](https://doi.org/10.1371/journal.pcbi.1002158.g010).
Keep these local return-map coefficients distinct from the earlier
schematic. No claim about finite-amplitude saturation follows from them.

The [implementation](../tools/rule_validation_hex.py) checks the projected
cubic terms by direct nonlinear integration. Centered differences at
amplitudes 0.0002 and 0.0001 cancel the linear and even-order terms.
The maximum absolute discrepancy for the stripe and mixed projections is
0.0121 at 55 ms and 0.0022 at 110 ms. The grid test also repeats the
110 ms calculation at nine samples per coordinate.

## Space–time responses and coupled fields

The [spatial solver](../tools/rule_validation_fields.py) uses periodic
normalized Gaussian kernels, Fourier convolution and explicit midpoint
time stepping. It draws initial E and I rates uniformly between 0.16 and
0.24. We chose the seeds, averaging windows, time steps and reduced grids.
Here D = A². The arrays are generated simulations, not digitized panels.

For [Figure 2](https://doi.org/10.1371/journal.pcbi.1002158.g002) each
100-site ring runs for 40 forcing periods at 256 steps per period with
seed 1 and A = 0.8. Each `data_base64` field decodes to unsigned 8-bit
excitatory rates on a fixed 0–1 scale, one row per millisecond in ascending
time order. The short-period fields span 500 ms, the others 1000 ms.
We remove the instantaneous spatial mean before measuring correlations
over the last eight periods.

| Period (ms) | Dominant cycles | Correlation after T | Correlation after 2T |
|---|---:|---:|---:|
| 42 | 3 | −0.981 | 1.000 |
| 45 | 4 | −0.762 | 1.000 |
| 50 | 4 | −0.722 | 1.000 |
| 55 | 4 | −0.733 | 1.000 |
| 108 | 4 | 1.000 | 1.000 |
| 118 | 5 | 1.000 | 0.999 |

[Figure 3](https://doi.org/10.1371/journal.pcbi.1002158.g003) has 60
one-dimensional grid samples. [Figure 6](https://doi.org/10.1371/journal.pcbi.1002158.g006)
has six 64 by 64 probes. Both use seed 1 and the mean absolute deviation
from the instantaneous activity of the first site, averaged over all
sites and the final four periods. This divides the spatial integral by
domain size. The 2D deviations at A = 0.8 are 0.0496, below 0.000001,
and 0.00967 for 55, 85 and 120 ms, respectively. Relative temporal
correlation alone can look large after spatial contrast has decayed.
These probes do not resolve complete source-grid boundaries.

For [Figure 11](https://doi.org/10.1371/journal.pcbi.1002158.g011), paired
64 by 64 fields use seed pairs (1, 2) and (3, 4), A = 0.8 and 128 steps
per period. The last four of 16 periods supply a same-site correlation
after subtracting each instantaneous spatial mean. With coupling 0.02,
the correlations at 55 ms are 0.988 and 0.991, compared with −0.026 and
−0.074 without coupling. At 120 ms both exceed 0.9999 with coupling,
compared with 0.133 and 0.066 without. The report retains spatial standard
deviations to distinguish alignment from collapse to uniformity. This is
a finite-time alignment test over two starts at each period.
