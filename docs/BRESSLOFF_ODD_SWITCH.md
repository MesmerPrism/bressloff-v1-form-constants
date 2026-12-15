# Figure 38 · odd-zero switch investigation

This study follows the negative-product roll family through its first
translation-free odd zero. It uses the project finite model only and owns
`tools/bressloff_odd_switch.py` plus
`reports/bressloff-odd-switch.json`.

## Measurements

The leading odd rate changes sign on all three retained grids. The controlled
bracket is `Y=[0.0114000000, 0.0114875000]`; linear corrected zeros are:

| retained grid | zero | signed switch checks |
|---:|---:|---|
| N19 | 0.0114554365559614 | α = −0.010, −0.005, +0.005, +0.010 |
| N25 | 0.0114554365560951 | α = −0.005, +0.005 |
| N31 | 0.0114554365559380 | α = −0.005, +0.005 |

The spread of the three zero estimates is below `1.4e-13` for this numerical
procedure; this is grid agreement only, not an interpolation-accuracy bound.
Every signed switch listed in the report is classified as a
nontrivial stationary candidate. Corrected square bordered GMRES used the full
physical `Padded.rhs`, two translation gauges, and a prescribed signed odd
amplitude. N19 α=±0.005 gave unbordered 3N residuals about `2.7e-13`, 5N
residuals about `2.7e-13`, independent oversampled residuals of the same order,
and gauge residuals below `2e-13`. α=+0.010 also converged with 3N
`3.70e-13`. Both signs have equal product modulus and opposite product phase;
their inversion-odd and sampled translation distances are nonzero.

The N25/N31 checks reproduce the same local switch at α=±0.005. These are
stationary branch candidates, not a proof of a global connection. The tested
finite amplitudes remain local to the odd zero and do not determine which
remote family they approach. No branch turning, rank loss, product-zero event,
or equal-hexagon intersection was established by this bounded pass.

## Numerical safeguards and limits

The physical Jacobian is `J=μ D M−I`, not self-adjoint. The implementation
tests the exact retained-grid adjoint
`J*=μ P[D K L(·)]−I` by dot products and tests `J` against centered physical
finite differences at a non-even perturbation. The switch solve is square and
bordered in `(u,e,λx,λy)` with the full physical residual, a field-block
preconditioner, GMRES, and residual-decreasing line search. Final status uses
unbordered 3N/5N and independent residuals, all three gauges, nonzero invariant
phase, and continuous translation distance; it does not
use the previous residual history as a convergence claim.

This is sampled finite-grid evidence. Failure outside the listed amplitudes
would be a numerical boundary, not an exclusion. The next discriminating step
is pseudo-arclength continuation of the switched state in α (or a second
invariant phase coordinate), with singular-value/rank tracking and a larger
translation mesh to determine whether the local odd branch turns toward the
negative roll, product zero, or another stationary family.

## Replay

```powershell
$env:PYTHONPATH = 'tools'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$tmp = Join-Path $env:TEMP 'bressloff-odd-switch-replay'
python tools\bressloff_odd_switch.py `
  --work "$tmp\work" `
  --out "$tmp\odd-switch.json" `
  --phase full `
  --checkpoint "$tmp\work\odd-crossing-n19.npz"
```

Focused verification:

```powershell
$env:PYTHONPATH = 'tools'
python -m unittest tools/test_bressloff_odd_switch.py
python -m unittest tools/test_bressloff_odd_switch.py tools/test_bressloff_roll_bridge.py
```
The report also records the inversion-odd distance normalized by the full
physical-field norm, so the switch is not judged from an absolute residual
alone.
