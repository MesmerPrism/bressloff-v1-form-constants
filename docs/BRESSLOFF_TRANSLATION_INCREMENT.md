# Bressloff translation increment bound

This arithmetic-only tool gives a conditional lower bound for the increment
`D(q)-D(0)` of the fixed-basis two-mode Schur complement of clipped `H`, using
accepted generated `N=21,27,33`, `M=96` reports and archived approximate `W`.
It uses no scientific imports, solvers, field updates, eigensolves, support or
parity assumptions.

For `a <= r <= b`, let `x=e0/g`, `u=sqrt(1+x^2)`, `v=u+b*w`, and
`gamma=g-tau-b*l1-b^2*l2/2-b^3*l3/6`. The trial first coefficient is bounded
by `linear_norm+2*x*e1+l1*x^2`; the trial second coefficient is bounded below
by `k-l2*(x+x^2/2)-2*w*l1*x`. The cubic trial loss is
`b*(l1*w^2+l2*u*w+b*l2*w^2/2+l3*v^2/6)`, the tail loss is `tau*v^2/a^2`,
and the complement residual divided by `r` is bounded by
`e1+l1*x+b*(l2*v/2+l1*w+b*l3*v/6)+tau*v/a`.

Thus the reported conditional bound is

```text
D(q)-D(0) >= r^2 * (second-first/a-cubic_loss-tail_loss-residual^2/gamma).
```

The nominal run inflates stored upper constants additively by `5e-12`, reduces
stored lower `g` and `k` by `5e-12`, and doubles analytic `tau`. A separate
`1e-11` additive comparison is reported. These are new coefficient-level error
hypotheses. The original absolute `5e-12` annulus allowance is retained only
as `5e-12/a^2` at the inner radius; it is not subtracted again, since that
would swamp the rise at `a=1e-8`.

This is conditional finite arithmetic evidence only: no absolute stability,
neutrality, calibration, continuum, or exact all-angle claim. Measured
constants remain hypotheses, and `W` is not an exact derivative.

## Plain result table

At `a=1e-8`, `b=3.7e-5`, the normalized lower coefficient is positive for
all three accepted finite widths under both coefficient-level assumptions:

| N | nominal `5e-12` | comparison `1e-11` | scope |
|---:|---:|---:|---|
| 21 | 0.00330524107752 | 0.00280523093084 | conditional finite M96 |
| 27 | 0.00321846761478 | 0.00271846147170 | conditional finite M96 |
| 33 | 0.00317212530430 | 0.00267211694858 | conditional finite M96 |

These are sufficient-bound coefficients, not measured eigenvalue signs. They
depend on the accepted fixed basis, clipped `H0`, Weyl/coercivity controls,
stored derivative/tensor bounds, doubled analytic `tau`, and archived
approximate `W`. They do not establish absolute stability, neutrality,
calibration, a continuum statement, or a claim that projected terms never
cross individually.

## Hypotheses and derivation

The finite Fourier representation is real symmetric because the field and
slopes are even. Complexification uses adjoints, so the compression remains
self-adjoint. `T` is exact orthonormal and `Q` is the complementary inclusion:
`QQ*=I-TT*`. Hence `||Q*H0T||=||QQ*H0T||<=e0`, using the accepted `_project`
control. The accepted controls also require Weyl ordering and check the
coercive complement relation `g = Weyl_rhs - e0`; this is a hypothesis of the
certificate, not a fresh solve.

`U=T+QX` is exact algebraically. `W` is archived approximate data, not an
exact derivative. With
`F(T,W)=T*H'T-W*H0T-T*H0W`, replacement of `T` by `U` changes `F` by
`X*Q*(H'T-H0W)+adjoint+X*Q*H'QX`, bounded by
`2*x*e1+l1*x^2`. The second trial coefficient changes by at most
`l2*(x+x^2/2)+2*w*l1*x`. Directional `F`, `e1`, and `w` bounds use contraction
Cauchy–Schwarz on ordered block spectral norms. `k` is the `_circle` minimum
eigenvalue less the explicit grid-gap loss
`pi/65536*hypot(||B||,||C||)`. Stored `F` and `k` therefore enter as
inequalities with losses, never as exact displaced identities.

For cutoffs, Taylor expansion is applied to the fully *unclipped* quadrature
at every shift. The actual-minus-full defect at the shifted point and at zero
is then added arbitrarily. Each omitted sum is at most
`0.1*2*exp(-50)` because the weights sum to 2, giving
`tau=.4*exp(-50)*mu*slope_max^2`. This `tau` appears in `gamma`, the graph
residual, and the trial loss. No exact support or parity crossing is used.

The angular padding guard enumerates every `(i,j)` on N=21, 27, and 33. It
finds `min |Q*sqrt(i^2-i*j+j^2)-10| = 0.03601757392636884`; subtracting
`Q*sqrt(1.5)*0.000037` leaves `0.03597209515047325`. Thus the window is at
most `2*(asin(10/(10+0.03597209515047325))+1e-12) = 2.9722064853571646 < pi`.
Below radius 10 there is an exact single copy; above it this clearance guards
the angular window. It does not assume individual projected terms never cross.

Finally, the block Schur identity cancels exactly at the displaced point. The
complement residual is therefore penalized with the displaced denominator
`gamma`, not fixed `g`. The old absolute `5e-12` arithmetic allowance is shown
only in comparison (`5e-12/a^2`), since subtracting it again would swamp the
increment near `a=1e-8`.

## Reproduction

From this directory, using the accepted report paths:

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python tools/bressloff_translation_increment.py `
  --n21 reports/bressloff-translation-weighted.json `
  --n27 reports/bressloff-translation-27.json `
  --n33 reports/bressloff-translation-33.json `
  --a 1e-8 --b 3.7e-5 `
  --out reports/bressloff-translation-increment.json
python -m unittest discover -s tools -p test_bressloff_translation_increment.py
```
