# Figure 38 · Weak Bloch rate at 96 orientations

This diagnostic uses the weak oblique WIDER shift
`(0.009003755154396532, 0.004017676080134898)` at `q = 1.0036017573926368`,
`mu = 0.9953930048807454`, bias `0.01`, and aperture orders 2273 (N=243) and
2617 (N=279). It consumes only the atomically generated `m96-243.npy` and
`m96-279.npy` files in `Figure38-115`.

The operator is matrix-free: orientations and response-grid lifts are streamed
one at a time, and no dense 96 × 3N allocation is made. The primary bounded
result is a two-dimensional translated trial. Its full operator residual is
reported, but it is not an eigenvalue, full spectral result, or continuum
inference. Earlier 48-orientation rates are comparison references only and are
never silently substituted.

## Replay

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_rate.py --field-root Figure38-115 --out replay/angular-rate.json
python -m unittest discover -s tools -p 'test_bressloff_angular_rate.py'
```

Each run recomputes the trial for every available field. Each row gives the
SHA-256 of its corrected 96-orientation input. The [field report](BRESSLOFF_ANGULAR_FIELDS.md)
records the separate hashes of the 48-orientation inputs used in the correction.

The larger projected rates were −9.70889 × 10⁻⁷ at N = 243 and −9.69433 × 10⁻⁷
at N = 279. Their residuals were about 1.74 × 10⁻⁴. These residuals exceed the
magnitudes of the projected rates by two orders of magnitude. The
[full eigenpair calculation](BRESSLOFF_ANGULAR_KRYLOV.md) tests the error
from restricting the trial space to translations.
