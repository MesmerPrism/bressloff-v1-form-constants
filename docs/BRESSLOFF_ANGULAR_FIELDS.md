# Bressloff angular field exports

This report replays the verified preconditioned Type-II alternative solver at
96 orientations for the archived WIDER fields, sequentially at `N=243` and
`N=279`. It uses four raw steps, streamed `3N` nonlinear evaluations, the
physical local operator, and a six-state history. Each exported field is saved
only after a fresh full-map check at max residual `<= 1e-12`.

Run with one process and single-threaded BLAS.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_fields.py `
  --fields Figure38-wider-fields.zip `
  --out replay/angular-fields.json `
  --output-dir Figure38-115
```

The command runs `N=243` first, then `N=279`; each output is a real
`float64 (N,N,96)` array written through a temporary sibling and atomic rename.
The report records the field SHA256, upstream and archived actual-field hashes,
parameters, fresh residual, and the relative RMS distance from the interpolated
1.14 field. The 1.14 triangle range is applied only to the corrected pair
`||R u243 - u279|| / ||u279||`, not to either individual angular correction.
The pair comparison is assembled afterward in four-angle batches with
`scipy.signal.resample`; it is not a new nonlinear solve.

To repeat the comparison alone, retain the two arrays and the report from the initial run.

```powershell
python tools/bressloff_angular_fields.py --assemble `
  --out replay/angular-fields.json --output-dir Figure38-115
```

Focused checks:

```powershell
python -m unittest discover -s tools -p 'test_bressloff_angular_*.py'
git diff --check
```

Evidence is conditional finite-grid stationarity only. The report makes no
stability or continuum claim and retains the exact next angular-resolution
comparison as the discriminating follow-up.
