# Figure 38 · Independent tail-convolution bridge

This report independently checks the omitted-mode bridge at both frozen grids.
For each of 96 orientations it forms the sampled response-slope Fourier array,
computes a full linear convolution with the centered tight-vector coefficients
on `p = 8N + 1`, zeros only the retained `N × N` square, and then aggregates
the high norm and first cosine/sine angular projection. The calculation uses
one orientation at a time to keep memory use low.

| N | p | sampled high | full high | High difference | sampled first | full first | First difference | tile allowance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 243 | 1945 | 0.0019112594500883494 | 0.0019112594500883518 | 2.39e-18 | 0.0016028590985173092 | 0.0016028590985173246 | 1.54e-17 | 1.9560e-5 |
| 279 | 2233 | 0.0016122731054599510 | 0.0016122731054599541 | 3.04e-18 | 0.0013558887716822344 | 0.0013558887716822396 | 5.20e-18 | 1.4233e-5 |

The empirical agreement is at floating-point roundoff for both norms. The
original tile allowances remain the tighter, model-specific bounds and are not
replaced by the looser combined checks. For reference, the newly derived
sampled-grid alias allowances are `8.906256986e-4` (N243) and
`7.353623825e-4` (N279). Adding them to the tile allowances gives the recorded
combined allowances `9.101856988e-4` and `7.495953908e-4`, respectively.

For strip width `h`, imaginary bound `B`, and slope bound `S_MAX`, the
independent coefficient-tail estimate is

```text
L = S_MAX / cos(B)^2
tail <= 4 L exp(-h (p+1)/2)
        / ((1-exp(-h)) tanh(h/2))
```

Twice this tail is recorded for the sampled-p-grid truncation/alias allowance.
This is an analytic floating-point diagnostic, not an interval certificate,
continuum result, stability result, or calibration claim.

## Replay

Run from the repository root with one BLAS thread and the project-generated
Figure38-115/116 inputs:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_tail_convolution.py `
  --fields Figure38-115 `
  --vectors Figure38-116/angular_polish `
  --out reports/bressloff-tail-convolution.json `
  --n 243 279
python -m unittest discover -s tools -p 'test_bressloff_tail_convolution.py'
```

The runner validates source hashes and vector unit norm before reusing an
existing row. Choose a fresh output path to recompute both rows. The report
contains `source_key`, `calibration_claim_allowed=false`, source hashes, scope,
limits, and the exact replay command. No directed rounding or interval
arithmetic is used. The next discriminating step is the same bridge on another
independently generated field/vector pair. A formal certificate would require
directed-rounding or interval bounds.
