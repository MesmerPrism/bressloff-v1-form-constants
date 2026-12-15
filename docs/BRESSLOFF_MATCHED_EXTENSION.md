# Bressloff matched extension

This diagnostic independently continues the Figure 38 reverse-45 field from
excess gain `0.1` to the exact target `0.10499142804688863`. It uses the
read-only generated `Figure38-connection` fields, a 5N physical Newton
corrector with two translation gauges, 3N informational residuals, and an
independent 7N residual. The branch guard checks nonzero wave magnitudes and
the invariant product phase at every accepted step.

Run from the repository root with one CPU:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_matched_extension.py --connection-folder Figure38-connection --archive Figure38-115.zip --out replay/matched-extension.json --save-path replay/reverse-45-endpoint.npy
```

The report records archive hash verification, start checks, each accepted
gain, all residual levels, the endpoint hash, product phase, sorted wave
magnitude lower bound, and translation-adjusted upper distance. Wave
coefficients are `h.waves.conj() @ u.ravel() / u.size`; the lower bound is
`sqrt(2) * ||sorted(reverse)-sorted(switched)|| / reverse_rms`. The lower and
upper distances are comparison bounds, not an attained metric or a global
branch statement. The saved 1.15 endpoint is read from the archive and is not
modified.

Run the focused checks with
`python -m unittest discover -s tools -p test_bressloff_matched_extension.py`.
