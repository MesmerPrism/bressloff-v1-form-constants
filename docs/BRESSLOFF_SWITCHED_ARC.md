# Guarded switched N45 arc

This standalone study replays the accepted α=28 N25 stored state through the
verified .10 N45 path, using 17 gain steps of at most .001. Each candidate is
checked for nonzero retained coefficients, invariant phase near -1.578, 3N and
5N residuals, independent 3N residual, and translation gauge leakage.

After the guarded .10 endpoint and adjacent predecessor are atomically saved,
one genuine bordered `(u,gain)` secant-hyperplane predictor/corrector is
attempted with normalized arclength `ds=.08`; it reached actual excess
0.1007985676. A failed branch, physical, gauge, or hyperplane guard is
reported as unresolved and is never presented as a roll continuation.

Replay with one thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_switched_arc.py `
  --save-folder Figure38-115 `
  --out replay/switched-arc.json
```

To reuse the two saved fields, pass `--resume`. This reads the preceding
gain from the [prior equal-gain comparison](../reports/bressloff-odd-compare.json)
and checks both fields before repeating the bordered step. The output path
can be new.

The generated `.npy` files are valid real `(45,45,48)` fields and are written
only after all guards pass. This is a local finite-grid diagnostic, not a
global branch or stability claim; only one post-.10 arc step was attempted.
The exact next step is another signed bordered step at `ds<=.08` after
inspecting the saved residuals.
