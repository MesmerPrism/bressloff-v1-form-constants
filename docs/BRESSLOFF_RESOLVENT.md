# Figure 38 · Corrected padded-grid resolvent trial

This replaces the earlier invalid `1.91` calculation. The prior result used
the wrong quadrature normalization, wrong FFT ordering, discarded complex
components, and a downsampled slope that was not a valid comparison field.

## Correct comparison

For `A = μDM`, use the selfadjoint response-variable form

```text
C = M⁻¹ − μD,       D <= local + τI + B,
B = max(lateral − τ, 0),
H = diag(1/slope) − μ(local + τI).
```

The trial quantity is

```text
μ x* B^(1/2) H⁻¹ B^(1/2) x / (x*x).
```

The implementation uses the actual padded `3n × 3n × 48` slope from the
archived field. It does not compress the slope to n×n. The lateral symbol is
computed with the native convention: raw `roots_legendre` weights sum to 2
and the multiplier is `.1`. Centered frequency arrays are converted to plain
FFT ordering with `ifftshift`; all FFT actions remain complex.

The trial vector is the Fourier projection of the complex translation
derivative `(∂x+i∂y)u`, weighted by `sqrt(B)`, restricted to wave radius 12.
The H inverse is not formed. For `w=sqrt(B)x`, y is computed at every padded
spatial point with streamed real-symmetric 48×48 solves. The identity

```text
2 Re(w*y) − y*H y <= w*H⁻¹w
```

validates the reported lower bound for the computed y. This is a lower-bound
trial measurement, never a certification flag.

## Corrected measurements

| field | padded grid | angular nodes | source hash checked | H uniform lower bound | solved points | variational lower quotient | identity relative defect |
|---:|---:|---:|---|---:|---:|---:|---:|
| 243 | 729²×48 | 2273 | yes | 0.002671463226 | 531441 | 0.9996451950 | 4.91×10⁻16 |
| 279 | 837²×48 | 2617 | yes | 0.002671463204 | 700569 | 0.9991387246 | 2.48×10⁻16 |

Both lower bounds are below one, so this trial is inconclusive. It neither
certifies the sufficient condition nor demonstrates instability. The streamed
variational identity is numerically exact at the displayed precision; the
remaining issue is that the chosen translation trial does not reach one.

## Independent checks and limits

Tests compare the native high-order symbol against `bressloff_wider.symbol`,
verify the raw-weight/.1 normalization, exercise centered-to-FFT alignment,
check complex Hermitian action on random shifted small grids, and verify the
variational expression. Field SHA-256 values are checked against
`reports/bressloff-wider.json` before measurement.

This remains finite, fixed-shift, 48-orientation work. It does not address the
zero-shift translation kernel, angular continuum, or full exceptional-space
resolvent. The next discriminating step is a better trial vector (for example
a field-adapted Ritz vector) whose variational lower bound can resolve the
small gap to one. The present values do not prove a spectral gap or
instability.

## Replay

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:PYTHONPATH = 'tools'
python tools/bressloff_resolvent.py `
  --states C:\path\to\Figure38-wider `
  --out reports/bressloff-resolvent.json
python -m unittest discover -s tools -p 'test_bressloff_resolvent.py'
```

Only project-generated `Figure38-*` field data are required.
