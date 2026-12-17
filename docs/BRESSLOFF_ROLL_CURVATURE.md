# Bressloff negative paired-roll curvature

This generated finite-grid calculation measures the local excess-gain
curvature of the negative paired roll. It is conditional and local. Both
`stability_claim_allowed` and `calibration_claim_allowed` are false.

## Results

The paired crossing is `e0 = mu/mu_c - 1 = 0.0002491251070`.

| retained N | angular M | coefficient grid | `X0` | `X(w)` | `c` |
|---:|---:|---:|---:|---:|---:|
| 19 | 48 | 95 (5N) | -0.0128304174340 | -90.5784969356 | 6.44237934153 |
| 25 | 48 | 125 (5N) | -0.0128304174342 | -90.5784969363 | 6.44237934161 |

The N19/N25 curvature difference is below `8e-11`. The solvability
denominators are `2146.5222` and `3716.2781`, respectively. Stationary
residuals at 5N are below `2.4e-15` for both cases. The 5N and 7N `Jv` and
adjoint-null residuals are below `4.4e-12`, well below the `1e-10` guard. An
independent inner-product adjoint identity probe,
`|<l,Jq>-<J^T l,q>|`, is below `3.2e-13`.

At N19, the absolute second- and third-order residual norms are
`2.16e-9` and `1.65e-7` at 5N, with relative norms `2.13e-10` and `1.71e-10`.
At N25 they are `2.85e-9` and `2.25e-7`, with the same relative scale.
The 7N values agree at the displayed precision.

For `Y = +/-1e-3, +/-5e-4, +/-2.5e-4`, the tool compares amplitudes extracted from
the cubic trial field to its polynomial coefficients. Agreement checks the
normalization. A separate 7N stationary residual measures how well that
trial field solves the equations. The largest 7N residual is about `1.96e-9` at `|Y|=1e-3`
and decreases to about `7.3e-12` at `|Y|=2.5e-4`.

## Analytic reduction

Let

```
F(u,e) = mu_c (1+e) K R(u) - u,
R(u) = tanh(u)/(1-b tanh(u)).
```

The coefficient solve uses `Padded` at 5N. For a retained perturbation `q`,
the Jacobian action is exactly

```
J q = mu_c (1+e0) K_5 [R'(u0) lift_5(even(q))] - q.
```

The computation restricts the nonlinear term to inversion-even fields.
The resulting `-1` on the odd subspace is an artifact of that restriction.
The physical odd spectrum requires a separate calculation. The null vector is normalized by the explicit
physical row `Y(q)=(A2+A3)/2`, with `Y(v)=1`. Both quadratic correctors and
the cubic corrector use the explicit gauges `Y(w)=Y(z)=0`.

The pointwise derivatives are analytic. With `t=tanh(u)`, `d=1-bt`, and
`s=1-t^2`,

```
R'   = s/d^2
R''  = s[-2t/d^2 + 2b s/d^3]
R''' = s[-2t B + s B_t]
B    = -2t/d^2 + 2b s/d^3
B_t  = -2/d^2 - 8bt/d^3 + 6b^2 s/d^4.
```

Products are formed on the response grid as `lift(v)*lift(w)` and
`lift(v)*lift(w)*lift(z)`, then multiplied by the corresponding response
derivative and projected through the padded operator. No finite differences or
branch fits enter the coefficient.

Writing `F2` and `F3` for the resulting analytic multilinear derivatives,

```
J w0 = -F2(v,v)/2
J w1 = -F_e
w     = w0 + c w1

c = - <l, F2(v,w0) + F3(v,v,v)/6>
      / <l, F2(v,w1) + F_ue(v)>.
```

The left mode is the verified slope-weighted mode
`l = project_5(R'(u0) lift_5(v))`. Its adjoint probe is evaluated independently
as
`J^T l = gain project_5(R'(u0) lift_5(K_native l)) - l`; the report also
stores the independent inner-product identity residual for a deterministic
probe vector. The padded roll Newton correction uses `J delta = -F`, so the
field update is `u <- u + delta` with the negative residual on the right-hand
side.

## Scope and reproducibility

The calculation is restricted to the finite kernel, inversion-even periodic
cell, bias `0.01`, and the local negative paired crossing. It does not imply a
global continuation, stability exchange, continuum limit, calibration, or
agreement with published artwork. The 7N calculation reuses the 5N-derived
`v,w,z` and checks them independently; it is not a second fit.

From the project root, the report command is:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_roll_curvature.py --source-root tools --out reports/bressloff-roll-curvature.json
```
