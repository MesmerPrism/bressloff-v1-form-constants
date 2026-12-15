# Switched-state actual eigenpair

This is an independent follow-up to the finite N45 growth witness. It uses
the supplied generated `45 x 45 x 48` field at excess gain `e=.10` without
correction or continuation.

Run from the repository root with one CPU thread:

```powershell
$env:PYTHONPATH = "tools"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python tools/bressloff_switched_eigenpair.py `
  --field Figure38-115/switched-45-10.npy `
  --growth-report reports/bressloff-switched-growth.json `
  --out replay/switched-eigenpair.json
```

The operator supplied to `scipy.sparse.linalg.eigs` is exactly `v -> Jv+v`
with `which=LR`, `k=1`, bounded `ncv`, tolerance, and iteration count. The
reported physical rate subtracts the identity once. The 3N eigenvector seeds
the 5N solve. Each pair records Euclidean and slope-metric residuals, a
centered nonlinear finite-difference Rayleigh check, and translation leakage
in the slope metric. Physical 3N/5N residual controls and the field SHA are
checked against the growth report.

A positive, small-residual pair is evidence of an actual positive eigenvalue
and a lower witness for the spectral maximum. It is not a claim that the
computed pair is maximal, nor that it is the near-onset mode. The report
keeps those distinctions and gives the next discriminating step.

Focused verification:

```powershell
$env:PYTHONPATH = "tools"
python tools/test_bressloff_switched_eigenpair.py -v
python -m py_compile tools/bressloff_switched_eigenpair.py
git diff --check -- tools/bressloff_switched_eigenpair.py `
  tools/test_bressloff_switched_eigenpair.py `
  reports/bressloff-switched-eigenpair.json `
  docs/BRESSLOFF_SWITCHED_EIGENPAIR.md
```
