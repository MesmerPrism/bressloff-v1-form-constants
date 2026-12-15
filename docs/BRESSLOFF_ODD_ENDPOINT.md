# Bressloff odd-path endpoint

This is a bounded numerical endpoint check for the translation-free odd stationary path from Figure 38. It continues the verified signed gauge on the N25 grid from normalized alpha 12 through finite secant steps 14, 16, and onward. The final steps to `e = 0.10` are corrected with a fixed-gain bordered Newton system containing the two translation gauges and two multiplier columns.

The generated evidence is in [bressloff-odd-endpoint.json](../reports/bressloff-odd-endpoint.json). The script is [bressloff_odd_endpoint.py](../tools/bressloff_odd_endpoint.py), and its focused check is [test_bressloff_odd_endpoint.py](../tools/test_bressloff_odd_endpoint.py).

Residuals retain the original physical 3N and 5N evidence, then separately use 5N for both `F` and its Jacobian. De-aliased steps report original 3N, physical 5N, independent 5N, and physical 7N. Near the requested gain, `1e-10` applies to the 5N/7N checks; the original 3N defect is not substituted or hidden. Product phase is unwrapped along the successful sequence, while amplitudes and product magnitude test for zeros or a real-product approach.

The report does not solve a cubic/WIDER reference. It records the existing `bressloff-connection.json` reverse-45 and the N279 field amplitudes from `bressloff-wider.json` as references at different spatial cutoffs. They are not field identity or branch-match evidence.

## First endpoint result

The N25 signed continuation remains explicitly limited at normalized alpha 28 (`e=0.0839170764`); its alpha-30 5N residual is `1.56e-10` and is preserved as original evidence. Fourier transfer to N31 and correction at alpha 26 and 28 were continuous. Using the 5N operator for both residual and Jacobian, N31 converged at fixed gains `.093057`, `.095`, `.0975`, and `.10`; each 5N/7N residual was at most `1.0e-15` and independent 5N was at most `1.2e-15`. At `.10`, the original 3N defect was `1.95e-10`, explicitly showing the response-grid sampling mismatch. The invariant product phase changed from about `-1.57741` to `-1.57825`, while magnitudes grew without collapse and the product magnitude rose from `0.00346` to `0.00394`.

The N39 confirmation at `.10` converged with original 3N defect `8.08e-11`, 5N `7.88e-16`, independent 5N `8.88e-16`, and 7N `1.22e-15`; its phase was `-1.57830` and product magnitude `0.00394`. This supports a de-aliased finite-grid endpoint, not a continuum or global branch claim. No fold, roll, zero, or real-branch meeting is resolved. The alpha-32 N31 3N/5N route remains a separate failure record.

Reproduce with one foreground process and a caller-selected temporary directory:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
$work = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
python tools/bressloff_odd_endpoint.py --out (Join-Path $work.FullName 'endpoint.json') --temp-dir $work.FullName
python -m unittest tools/test_bressloff_odd_endpoint.py
```

No calibration claim is allowed. The finite-kernel implementation uses generated summary metrics only and cites source key `bressloff-2001`.
