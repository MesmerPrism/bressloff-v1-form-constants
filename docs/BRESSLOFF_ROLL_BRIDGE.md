# Figure 38 · Negative-product roll bridge beyond Y=0.0032

This follow-up continues the negative-product family from the six prior roll
samples in [BRESSLOFF_CONNECTION.md](BRESSLOFF_CONNECTION.md).  It owns the
new [solver](../tools/bressloff_roll_bridge.py) and
[report](../reports/bressloff-roll-bridge.json); the earlier phase-bridge
study is unchanged.

## Result

Signed control of `Y=(A2+A3)/2`, with a secant predictor and augmented Newton
correction, produced 15 new stationary states from Y=0.004 through Y=0.1.
Every state retained X<0, Y,Z>0, and a negative triad product.  The family did
not approach product zero or a negative-product equal hexagon in this range.

| Y | excess | X | X/Y | X·Y·Z | leading odd rate |
|---:|---:|---:|---:|---:|---:|
| 0.004 | 0.0003563620 | −0.0143115 | −3.57788 | −2.28984e−7 | +1.78311e−5 |
| 0.010 | 0.0010120333 | −0.0220634 | −2.20634 | −2.20634e−6 | +9.64069e−6 |
| 0.01144375 | 0.0012717629 | −0.0246317 | −2.15241 | −3.26e−6 | +9.98543e−8 |
| 0.0128 | 0.0015501171 | −0.0271636 | −2.12216 | −4.45048e−6 | −1.37690e−5 |
| 0.1 | 0.06562640 | −0.1887252 | −1.88725 | −1.88725e−3 | −5.80265e−3 |

The odd-rate sign change was refined using six additional controlled-Y Newton
states.  Its bracket is Y ∈ [0.0114437500, 0.0114875000], with linear estimate
Y = 0.0114556535.  All refined states remain negative-product stationary
solutions, so this is a local stability crossing, not evidence of a branch
intersection or phase escape.

## Diagnostics and limits

The maximum p=57 stationary residual is 3.39×10⁻¹⁵.  Re-evaluation on p=95
gave a maximum residual of 4.35×10⁻¹², classified as mesh agreement under the
report’s 10⁻⁸ diagnostic threshold.  Translation-free inversion-odd modes use
the existing translation-compressed odd operator and independent nonlinear
finite differences.  The leading odd mode is phase-like through the crossing
(phase share about 0.997); by Y=0.064 the leading mode’s phase share has fallen
to 3.5×10⁻⁵, so high-Y rates should not be interpreted as a pure triad-phase
mode.  The second odd rate remains negative throughout these samples.

Correction note: the regenerated report computes `second_phase_share` from the
second mode's physical finite-difference perturbation after inverse FFT, not
from its raw Fourier coefficient array. This changes only that diagnostic;
the stationary states, rates, residuals, and crossing bracket are unchanged.

The continuation establishes a stationary negative-product branch through
Y=0.1 on this finite one-cell model.  It does not establish a global
roll-to-hexagon connection, a continuum result, or absence of a disconnected
branch.  The numerical boundary beyond Y=0.1 is not explored here.  The
positive-product hexagon-side family remains distinct: no X=0 product event,
sign change, or negative-product equal-amplitude state was found.

## Replay

No external field archive is required; the two prior roll anchors are
reconstructed from the project-generated model and the continuation is then
replayed with one-thread BLAS settings:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$tmp = Join-Path $env:TEMP 'bressloff-roll-bridge-replay'
python tools/bressloff_roll_bridge.py `
  --work "$tmp\measurements" `
  --out "$tmp\roll-bridge.json" `
  --stop .1
```

Focused and adjacent verification:

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_bressloff_roll_bridge.py
python -m unittest tools/test_bressloff_roll_bridge.py tools/test_bressloff_triad.py tools/test_bressloff_connection.py
```
