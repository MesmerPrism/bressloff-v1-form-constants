# Positive Schur reduction

Research snapshot 1.16 gives a verified structural refinement for the
self-adjoint response form

`C = M^-1 - mu D`, with `V = M^-1 - 1/slope_max >= 0`.

Let `P_L+P_H=I` and suppose the high block obeys

`H = P_H C P_H >= delta I + P_H V P_H`, `delta > 0`.

Both the identity and the Fourier multiplier D preserve each block, so `B=P_H V P_L`.
For a low vector `l`, write the Schur penalty using its variational formula:

`<Bl,H^-1 Bl> = sup_{z in H} {2 Re <z,Vl> - <z,H z>}`.

Bound `H` below, then relax `z` from the high space to the entire space:

`<= sup_{z in H} {2 Re <z,Vl> - delta||z||^2 - <z,V z>}`
`<= sup_z {2 Re <z,Vl> - delta||z||^2 - <z,V z>}`
`= <l,V^2/(V+delta)l>`.

On the high space P_H z = z, hence the two quadratic forms agree there.
Only after this substitution do we allow all z in the second supremum.

This is rigorous for the stated finite self-adjoint operators. It does not
assume that `V` commutes with the low/high projections. In the commuting
sanity case the cross block vanishes and the inequality is generally strict;
the isolated dense tests check both that exact case and noncommuting cases.

## Quantitative WIDER evaluation

The report uses the existing uniform high gap with 10⁻¹² deducted to
cover rounding of the archived slope ceiling. It reads the saved slope
summaries for context. The obstruction holds for every positive V, so it
requires no field arrays. Both grids use the WIDER wave number 1.0036017573926368.

```text
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/bressloff_schur_positive.py --out reports/bressloff-schur-positive.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest tools/test_bressloff_schur_positive.py
git diff --check
```

The reduced form is

`T = cI - mu D + V delta/(V+delta) <= (c+delta)I - mu D`,
`c=1/slope_max`.

The exact low witness is the weak-shift plane wave `k=(1,0)` multiplied by
`cos(2*pi*j/m)`. Using the signed WIDER formula with `.1` raw Gauss weights,
its `D` Rayleigh value is approximately `1.1046027377` for both M48 and M96.
For a lower integration estimate, each positive integrand is bounded
below by a 4096-panel midpoint value minus its analytic Lipschitz error:
`|f'| <= 10 r^2 pi/3` for `f=exp(-z)-exp(-9z)`. This gives lateral lower
bounds about `0.10408494`, still enough that with
`delta=0.0030196927` the reduced-form upper bound is about `-0.096078`.
The critical minimum delta needed to avoid this specific obstruction is about
`0.09910`, far above the available high margin. Thus the positive
coercivity test fails for this reduced form. The upper bound on the
reduced form does not establish a physical instability.

## Evidence and limits

The dense check verifies the variational/operator inequality with deterministic
random positive matrices. An independent 96-node direct quadrature agrees
with the validated WIDER helper for both angular counts. The WIDER evaluation
is conditional on floating-point estimates and the high-gap certificate.
There is no directed rounding. This calculation does not
certify the actual low spectrum, continuum limit, or a frequency-dependent
penalty for individual vectors.
