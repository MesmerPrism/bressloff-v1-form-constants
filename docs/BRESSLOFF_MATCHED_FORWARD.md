# Two further equal-gain tests

Starting from the [matched 10.499143% endpoint](BRESSLOFF_MATCHED_EXTENSION.md),
the hexagon-side field reached the gains of steps 26 and 46 in the
[switched continuation](BRESSLOFF_SWITCHED_FORWARD.md). Six fixed-gain steps
reached the first match. Four additional steps reached the second. Each
step uses a secant predictor with gain increments no larger than 0.005.
The 5N corrector fixes two translations. Every new hexagon-side field
had a 7N residual below 7.3 × 10⁻¹⁵.

| Attained excess gain | Relative distance bracket |
|---|---:|
| 0.13095806265538582 | 0.6272652 to 0.6272828 |
| 0.15094055768557818 | 0.6359373 to 0.6359542 |

The [report](../reports/bressloff-matched-forward.json) uses the same
[orbit calculation](BRESSLOFF_ORBIT_DISTANCE.md) at both gains. Distances
are relative to the hexagon-side RMS. The bracket covers all translations
and all twelve spatial and channel symmetries at N45, M48. Its width
accounts for translation sampling. Neither spectral truncation error nor
roundoff is included. Separation at these two points leaves a possible
meeting at other gains open.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_matched_forward.py `
  --reverse-endpoint Figure38-116/matched_extension/reverse-45-endpoint.npy `
  --reverse-seed Figure38-connection/reverse-45-0.npy `
  --forward-reference Figure38-116/switched_forward/switched-forward-step-026.npy `
  --last-reference Figure38-116/switched_forward/switched-forward-endpoint.npy `
  --out replay/bressloff-matched-forward.json `
  --save-path replay/matched_forward/reverse-45-endpoint.npy
python -m unittest discover -s tools -p test_bressloff_matched_forward.py
```
