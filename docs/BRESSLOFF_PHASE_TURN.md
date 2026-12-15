# Bressloff invariant-phase turn

This diagnostic independently samples the signed odd-gauge branch around the
phase extremum reported by the odd-endpoint study. It reuses the verified
odd-trace/odd-arc bordered-GMRES method without modifying that study. N25 and
N31 are solved independently at normalized alpha 16 through 22 in increments
of 0.5. Strict residuals are retained; rows through the `1e-10` physical
acceptance limit are classified as `converged_near` when they exceed the
tighter `1.5e-14` criterion.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_phase_turn.py --out reports/bressloff-phase-turn.json
python -m unittest tools/test_bressloff_phase_turn.py
```

The launch wrapper should set `BRESSLOFF_PAUSE_MARKER` to the current Figure 38
pause-marker path before running. The tool refuses to launch if that configured
marker exists and uses an individual temporary directory.

## Evidence

Both independent grids place the largest (least negative) unwrapped product
phase at normalized alpha 19:

| grid | alpha of maximum | phase | distance from `-pi/2` | minimum amplitude sampled |
|---:|---:|---:|---:|---:|
| N25 | 19.0 | -1.5726559701 | 0.00185964 | 0.06567 |
| N31 | 19.0 | -1.5726610071 | 0.00186468 | 0.06567 |

The phase decreases again at alpha 22. Gain remains increasing across every
accepted sampled row, and no amplitude-collapse flag is raised. Rows at the
turn are strict or near-accepted under the stated residual limits; all
diagnostics remain in the report. The optional N45 correction, using a
prolonged N31 signed gauge at alpha 22, converged with 5N residual
`1.47e-15` and minimum amplitude `0.09119`.

This establishes a reproducible finite-grid phase extremum, not a fold of the
stationary solution. It does not exclude a later turn, a gain fold, or a
connection to another symmetry family. No calibration claim is made.

## Next discriminating step

Refine both sides of alpha 19 with steps no larger than 0.125 on N25 and N31,
then repeat a matched-gain N31/N45 correction. Compare the phase extremum
against the gain derivative and the bordered Jacobian before assigning any
solution-fold interpretation.
