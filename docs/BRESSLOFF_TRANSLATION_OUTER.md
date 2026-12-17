# Bressloff translation outer-radius audit

This is a fixed-`M=96` arithmetic extension of the stored weighted translation rows for `N=21`, `N=27`, and `N=33`. It uses no new field solve and no eigensolve. The weak-radius endpoint is held fixed as `a`; only the outer endpoint `b` is bisected.

## Result

The stored weak radius is `0.009859479091980988`. The calculation uses the exact bisection endpoint rounded down to `1e-9`; the separately reported conservative common endpoint is `0.0105`.

| width | positive-complement limit | weighted-coefficient limit | calculation endpoint |
|---:|---:|---:|---:|
| 21 | 0.010599759247220890 | 0.010531582816889014 | 0.010531582 |
| 27 | 0.016241196438264847 | 0.014714162470049813 | 0.014714162 |
| 33 | 0.012490907167742827 | 0.012304099120220114 | 0.012304099 |

The common calculation endpoint is `0.010531582`, controlled by the N21 weighted coefficient. The conservative common rounded endpoint is `0.0105`. At `0.0105`, the weighted-coefficient and positive-complement margins are:

| width | coefficient margin | complement margin | distance to coefficient limit |
|---:|---:|---:|---:|
| 21 | 0.0007037920052405972 | 0.000011213764262032718 | 0.000031582816889013515 |
| 27 | 0.0020647303585509323 | 0.0006760454206105558 | 0.004214162470049812 |
| 33 | 0.001975205880554355 | 0.00022732814757173625 | 0.0018040991202201134 |

The next `1e-9` step after each width's calculation endpoint fails its weighted sufficient coefficient. These are bound signs only. A failed bound is not an instability result.

These are bound signs only. A failed bound is not an instability result.

## Applicability audit

The reason for extending the stored inequalities is explicit in the existing project implementation:

- `tools/bressloff_translation_weighted.py:analyze` computes `l1` and `l2` from `d1` and `d2` evaluated at zero. They are Taylor coefficients at the base point, not global bounds. `row_coefficients` applies them as the linear and quadratic Taylor terms.
- `tools/bressloff_translation_refinement.py:third_directional_diagonal_bound` supplies global `l3`; the inline `l4` expression is in `tools/bressloff_translation_weighted.py`.
- The physical wave-shift operator norm is `Q*sqrt(3/2)`. Gaussian differences of derivative order 3 and 4 carry scale factors `1+27` and `1+81`.
- `tools/bressloff_translation_refinement.py:wider_tail_tau` supplies the separate `exp(-50)` tail contribution `tau`.
- The same fixed lattice, finite projection, kernel-shift cutoffs, and retained indices are used.

This distinction suffices for the Taylor inequality: the zero-point `l1/l2` coefficients describe the retained first and second Taylor terms, while global `l3/l4` bounds control the higher-order remainder and fourth-order trial loss. It does not assert that `l1` or `l2` bound derivatives at displaced shifts.

The cubic complement loss is retained exactly as `Delta = tau + b*l1 + b^2*l2/2 + b^3*l3/6`; the fourth-order trial loss retains `tau`, `T3`, `l2`, `l3`, `l4`, `w`, and `v_b`; the weighted remainder retains `E0/a`, `E1`, `b^2 E3`, the cubic `l3` term, the fourth-order `l4` term, and `tau*v_b/a`; and the 5e-12 arithmetic margin remains in the lower base coefficient.

The stored `g` is the zero-shift complementary gap. The calculation does not assume a uniform gap away from zero: it is conditional on the retained `g-Delta(b)>0` inequality and stored Weyl ordering.

This establishes applicability of the stored sufficient-bound formulas, not a new continuum or all-angle theorem. The source reports describe finite sampled evidence and explicitly do not claim global, calibration, or stability results.

## Reproduction

From the project root, with the three source reports available under `reports/`:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python tools/bressloff_translation_outer.py `
  --n21 reports/bressloff-translation-weighted.json `
  --n27 reports/bressloff-translation-27.json `
  --n33 reports/bressloff-translation-33.json `
  --out reports/bressloff-translation-outer.json
```

The output includes LF-normalized SHA-256 checks for all three inputs, exact report identity gates, each raw and rounded endpoint, separate complement and weighted-coefficient limits, endpoint rows, next-step guard rows, and both common endpoints.

## Verification and limitations

`tools/test_bressloff_translation_outer.py` checks the exact row arithmetic, distinguishes positive-complement loss from Schur-coefficient loss, verifies downward rounding, and rejects corrupt inputs, bad quantum, and mismatching prior rows. The analysis uses generated report inputs only, performs no fresh field solve or eigensolve, and makes no stability or calibration claim.
