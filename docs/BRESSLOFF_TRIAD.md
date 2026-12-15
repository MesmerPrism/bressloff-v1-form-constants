# Figure 38 · Can the unequal pattern change its phase?

**The phase perturbation decays at the turn and the hexagon, and grows
on the six unequal states near the roll.** No sampled state has a
neutral phase mode after removing translations. These results leave the
full roll-to-hexagon connection in [Bressloff et al. (2001), Figure 38](https://doi.org/10.1098/rstb.2000.0769)
open. The [previous calculation](BRESSLOFF_CONNECTION.md) followed
inversion-even fields. The new [measurements](../reports/bressloff-triad.json)
allow perturbations that break this symmetry.

## What could connect the two families?

Let the three complex wave coefficients be A₁, A₂ and A₃. Translating
the pattern leaves P = A₁A₂A₃ invariant because the wavevectors sum to
zero. Spatial inversion conjugates P. All sampled states on the path from
10% gain excess through the hexagon have P > 0. The sampled unequal states
approaching the roll have P < 0. A continuous path between the two must
either pass through P = 0 or leave the real axis. The phase can take
any angle off that axis. A nonzero imaginary part alone does not specify
the angle.

A smooth stationary family breaking inversion at a centered state would
require a zero eigenvalue in the inversion-odd space after removing the
two translations, assuming a regular local phase choice. This is a local
test. A growing mode by itself cannot establish a second stationary branch.
At a pure roll two amplitudes vanish, the phase is undefined and the
translation plane drops rank. We exclude that endpoint.

## Rates on one periodic cell

The [finite even model](BRESSLOFF_EXCHANGE.md) uses bias 0.01, a 120°
reciprocal basis, 48 orientations and 96 aperture nodes. The rates below
are per decay time at N = 19 retained modes per spatial direction. We use
X for the signed distinct amplitude and Y for the mean of the other two.
We translate the pattern so the latter two are positive. The gain column
gives 100(μ/μc − 1).

| Sample | Gain excess (%) | X/Y | Leading odd rate | Cubic phase estimate |
|---|---:|---:|---:|---:|
| Join to higher gains | 1.27017 | 0.01562 | −0.00477579 | −0.00300027 |
| Sampled turn | 0.0640494 | 0.679739 | −0.0000362262 | −0.0000247858 |
| Just below equality | 0.0708671 | 0.9975 | −0.0000397074 | −0.0000250254 |
| Hexagon | 0.0709729 | 1 | −0.0000397695 | −0.0000250441 |
| Just above equality | 0.0710796 | 1.0025 | −0.0000398321 | −0.0000250631 |
| Nearest sampled roll neighbor | 0.0249190 | −128.31 | +0.0000166607 | +0.0000168309 |

In the cubic amplitude equations the contribution to A₁′ from the
quadratic resonance is η times the conjugate of A₂A₃, with cyclic
counterparts for the other two waves. Linearizing the phase sum at
signed real amplitudes x, y, z gives −η(xy/z + xz/y + yz/x). We evaluate
this expression at the measured amplitudes. The signs agree throughout.
At the hexagon the measured magnitude is about 1.59 times this estimate.
For the [even shape modes](BRESSLOFF_CONNECTION.md) the turn and the
hexagon are near crossings. The odd phase rate stays well below zero
at both.

## Numerical checks

* We reconstruct each unequal field from the [connection report](../reports/bressloff-connection.json).
  We fix the gain at the join, X/Y near the hexagon and Y near the roll.
  The equal state uses the original hexagon solver at its recorded gain.
  Both stationary residual evaluations on the 3N response grid are below
  1.73 × 10⁻¹² in maximum norm.
* We project away the two translation derivatives using the response-slope
  inner product. Their largest unprojected residual is 1.36 × 10⁻¹⁰.
  We compute the two rightmost rates of the odd Jacobian with Arnoldi.
  Every second rate is below −0.00704. The largest defect of either
  eigenpair in an independent unprojected physical-space probe is below
  1.98 × 10⁻¹¹. The probe combines centered differences at peak field
  displacements 0.0002 and 0.0001 by Richardson extrapolation.
* To identify the leading mode, we take its squared Euclidean cosine
  with the field gradient of arg P. At a real triad this gradient is
  proportional to the sum of the three sine profiles divided by their
  signed amplitudes. The squared cosine exceeds 0.9995 near onset and
  0.9468 at the join. It is below 0.000092 for each second mode.
* Repeating the turn, the two unequal states closest to equality and
  the nearest roll-side state at N = 25 changes the leading rate by at
  most 1.29 × 10⁻¹³ at matched amplitude constraints. The gain excess
  shifts by at most 2.21 × 10⁻¹² in fractional units. At the join we
  hold gain fixed and the rate shifts by 6.79 × 10⁻⁹.

The 16 primary and five refinement measurements give no bound between
samples, in the continuum, or on larger cells. The residuals check
computed modes and cannot exclude a missed eigenpair. A phase bifurcation
elsewhere or a path through a vanishing coefficient remains possible.

## Independent overlap calculation

Set t = 2φ, u(t) = cos t + c cos 3t and γ(θ) = mean[u(t)²u(t−θ)²].
Here c is the toy third-harmonic amplitude, separate from logistic bias.
A 120° orientation shift corresponds to θ = 4π/3. Squaring the Fourier
series by exact rational convolution and pairing opposite frequencies
with weight 2 cos(4πk/3) − 1 gives

    2γ(4π/3) − γ(0) = −c − 3c²/2 + 3c⁴/8.

Direct 64-point quadrature agrees to 5.0 × 10⁻¹⁶ over five test values.
The negative first-order term agrees with the [selection calculation](BRESSLOFF_SELECTION.md)
for small positive c. With the full unit-RMS critical angular profiles
the direct gap is −0.0287210. Including the shifted response and feedback
through noncritical modes gives −0.0288569 at bias 0.01. The toy identity
checks the sign convention. It does not fix a parameter set for Figure 38.

## Reproduce

Use the [Python dependencies](BRESSLOFF_REPRODUCTION.md) from the
repository root. No restart arrays are required. Omitting `--work` skips
intermediate files. To recheck saved rows add `--assemble` with the same
work directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_triad.py --out replay/triad.json --work replay/triad
python -m unittest discover -s tools -p test_bressloff_triad.py
```
