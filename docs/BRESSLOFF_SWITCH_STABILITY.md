# Bressloff switch stability

This focused diagnostic compares the roll-side unequal parent and the
non-even switched state at the switched state's common gain. It covers
normalized signed amplitudes `0.04` and `0.08` on retained grids `N=19` and
`N=25`.

The switched field is treated as general. No inversion-even/odd decomposition
is applied to it. Translation vectors are removed by projection in the
response metric, whose inner product is

```text
<v,w> = sum(slope * lift(v) * lift(w)) / p^2.
```

## Evidence

The report contains six-quadrature Rayleigh--Ritz diagnostics: real and
imaginary critical quadratures for each of the three waves. The largest Ritz
quotient is explicitly a trial-subspace witness, not a true leading
eigenvalue. A switching-direction trial quotient and the largest critical
quotient after removing that trial are reported separately, so a positive
other-direction result is not mislabelled as switching instability.

The bounded run produced four stationary comparison cases. The largest
unbordered residuals over parent and switched states were:

| check | maximum |
|---|---:|
| 3N | 2.83e-14 |
| 5N | 2.83e-14 |
| independent 3N | 2.83e-14 |
| translation Jacobian residual | 3.27e-13 |
| nonlinear derivative check | 2.78e-11 |

The response-metric Ritz maxima are positive at about `1.71--1.73e-6` for
both parent and switched fields, while the switching-direction trial
quotients are negative, from roughly `-8.9e-9` to `-3.3e-7`. Because this is a
positive self-adjoint response metric, a positive Ritz quotient is finite-grid
instability evidence by the Rayleigh principle: the top eigenvalue is at least
that quotient. The quotient is a lower bound, not an exact eigenvalue, and the
corrected nullspace removes only the component represented inside the Ritz
basis. The report records the measured nullspace orthogonality and the
switching trial's coordinate norm.

For the parent at normalized α=`0.08`, the bordered full-physical Newton
eigenpair solve resolved the same soft mode on both grids:

| grid | eigenvalue | eigen-residual | translation leakage | parent-trial overlap |
|---:|---:|---:|---:|---:|
| N19 | −3.574756e−8 | 1.11e−15 | 6.84e−19 | 0.999382 |
| N25 | −3.574756e−8 | 9.41e−16 | 4.74e−19 | 0.999382 |

This resolves the tested switching mode as slightly decaying at the common
gain, while the separate positive Ritz direction remains an instability
witness. It is not a claim about the full leading eigenpair of the switched
state; no parity restriction was used there.

## Switched-state positive eigenpair

At normalized α=`0.08`, the highest positive Ritz vector was reconstructed as
a physical field and used to initialize the same bordered full-physical
eigenpair solve on each switched state:

| grid | starting Ritz rate | resolved λ | eigen-residual | centered-FD Rayleigh sign | translation leakage | overlap with start |
|---:|---:|---:|---:|---|---:|---:|
| N19 | 1.714368e−6 | 1.188436e−4 | 3.17e−15 | positive | 2.19e−18 | 0.993882 |
| N25 | 1.714368e−6 | 1.188436e−4 | 2.96e−15 | positive | 1.27e−18 | 0.993882 |

The centered finite-difference Jacobian Rayleigh checks were positive at
`1.188436e−4` on both grids, with Jacobian finite-difference errors below
`2.17e−11`. This is a signed finite-grid local instability witness for the
switched state. It is not asserted to be dominant: the full spectrum was not
searched, and the parent soft mode remains a separate slightly negative
eigenpair.

## Reproduce

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_switch_stability.py --out reports/bressloff-switch-stability.json
```

The implementation uses a small dense Ritz calculation and refines selected
eigenpairs with a bordered Newton solve. The report records no failed cases.

## Limits and next step

The finite-grid residual and derivative checks support the numerical candidate
classification, but do not establish continuum stability. The Ritz values do
not resolve the full spectrum, and small values near zero must not be equated
with eigenvalues. The exact next discriminating step is a matrix-free
self-adjoint Lanczos solve on the full translation-complemented Jacobian of
the switched state, with an independently checked leading eigen-residual;
that is needed to rank the switched-state positive witness against the rest of
its spectrum.
