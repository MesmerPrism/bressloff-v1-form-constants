# Bressloff translation alignment 1.25

This is a generated-data-only, standard-library arithmetic study. It performs no numerical solves, eigensolves, or simulations. It does not modify the repository or use private materials.

## Independent budgeted derivation

For each `N=21,27,33`, the old reference is taken from the original translation report: `T0` is represented by `control.ordinary_low_projected_block`, its observed residual is `control.basis_defect`, and its `l1` multiplier bound is read from the same old control. The new quantities come from the completed rank report: `alpha = projected_block[2][2]`, `E`, `T_star_H0_Z_max_abs`, and measured `d`.

For each additive conditional input budget `B` in `{5e-14, 5e-12}`:

```text
e0   = old basis_defect + B
r    = rank E + sqrt(2) * T_star_H0_Z_max_abs + B
eta  = (e0 + r) / (alpha - lambda_max(sym(A0)) - 2B)
beta = (r + e0*eta) / sqrt(1 - eta^2)
E'   = hypot(e0, beta)
d'   = rank d + B + 2*(old l1 + B)*eta
Ritz'= max(lambda_max(sym(A0)) + B, alpha + B + beta) + e0
```

The old-block eigenvalue uses `(a+d+hypot(a-d,b+c))/2`, explicitly symmetrizing the reported old block. The factor `2` in `d'` is the trace-norm upper bound for the difference of the two unit rank-one projectors. The transported Ritz gate is `Ritz' < g4 - 1e-8`; the transported residual and derivative gates are `max(d', E') < 1e-8`. A case is rejected if the denominator is nonpositive, `eta >= 1`, or any measured input/control is invalid.

The projection step is `z'=(I-T0*T0*)z / ||(I-T0*T0*)z||`. The Sylvester estimate bounds the removed old-subspace component by `eta`; renormalization gives the displayed `beta` bound for the residual of the projected vector. The residual components in the old and transported-new directions are then bounded by `e0` and `beta`, giving `E'=hypot(e0,beta)`. The rank-one projector trace-norm estimate gives the factor `2` in `d'`. For the transported three-dimensional block, the two old directions are bounded by `lambda_max(sym(A0))+B`, the transported third diagonal by `alpha+B+beta`, and the coupling contribution by `e0`; their maximum is the displayed Ritz bound. These are sufficient finite-dimensional bounds under the stated same-`H` assumptions, not exact spectral identities.

The budgets are input uncertainties, not post hoc rounding labels. The generated report retains observed residuals separately from budget-inflated `e0` and `r`. The stored `g` from the relative report is checked positive and reused only as conditional arithmetic provenance; no other original error is claimed proved.

## Result and interpretation

Both requested budgets pass the transported Ritz, derivative, and residual ceilings for all three finite-grid cases. For every grid, the report also bisects monotonically in `B` from the verified pass endpoint `5e-12` to the verified fail endpoint `5e-10`, retaining a lower passing and upper failing bound. This transition is conditional on the sufficient bounds above; it is not an empirical stability threshold. The report includes the complete observed-bound negative-control row at `B=5e-10`. The loose-budget maximum `d'` is approximately `1.586e-9`; the maximum `E'` is approximately `7.073e-12`.

This alignment removes the need to assume that the old and new two-mode bases are identical in the relative split: the new third vector is projected and renormalized into the old `T0` complement. It still assumes the same finite ordinary real `H`, inner product, normalized new vector, and the stated conditional error allowances. It makes no continuum, stability, calibration, release, or exactness claim.

## Reproduction

Run from the repository root.

```text
python tools/bressloff_translation_alignment.py --translation21 reports/bressloff-translation-weighted.json --translation27 reports/bressloff-translation-27.json --translation33 reports/bressloff-translation-33.json --rank-report reports/bressloff-translation-rank.json --relative-report reports/bressloff-translation-relative.json --out reports/bressloff-translation-alignment.json
```

The report pins LF-normalized SHA-256 digests for all five observed input reports and rejects changed, duplicated, reordered, wrong-sized, mismatched, or unaccepted inputs. It also guards model/source identity, old controls, rank controls, field digests, and the relative-report arithmetic control. All claim flags remain false.
