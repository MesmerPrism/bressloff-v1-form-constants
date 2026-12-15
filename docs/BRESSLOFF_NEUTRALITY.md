# Figure 38 · When do uniform translations have zero growth rate?

**For a differentiable stationary pattern in a spatially homogeneous
equation, each independent translation is exactly neutral.** This
holds on the periodic cell with continuous spatial integration, even
after truncating the Fourier basis. Sampling the nonlinear response
on a fixed grid generally breaks that symmetry.

The [previous calculation](BRESSLOFF_TRANSLATIONS.md) linked the small
positive rates at coarse sampling to aliasing. Here we average over
sampling offsets and derive a conditional bound on two rates of the
**exactly integrated spatial projection at the saved field**. If the
assumptions on the field and the inversion-even spectral gap hold,
a contraction gives a nearby exact solution of the finite projection
within \(10^{-8}\) RMS. We have no certified gap bound. Existence for
the infinite-dimensional model remains open.

We use the same corrected restart at 10% above onset throughout. The
[generated field](BRESSLOFF_OVERSAMPLE.md) has 99 spatial modes per
axis, 48 orientations, a 120° reciprocal basis, the finite angular
kernel, bias 0.01 and 396 response samples per axis at correction.
This is one implementation of the orientation model in
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).

## Translation symmetry

Let \(T_s u(x)=u(x+s)\) on the periodic cell and \(D_j=\partial_{x_j}\)
in the two \(2\pi\)-periodic coordinates. Write

\[
F(u)=-u+\mu K P f(u),\qquad f(z)=\frac{\tanh z}{1-b\tanh z}.
\]

Here \(K\) is a spatial Fourier multiplier that mixes orientations.
The projection \(P\) either keeps the retained spatial modes by exact
integration or is the identity in the underlying homogeneous equation.
Both linear maps commute with translation, and the same scalar response
is applied at every position. Thus \(F(T_s u)=T_s F(u)\).
Differentiating along the translation orbit gives

\[
J(u)D_j u=D_jF(u).
\]

At a stationary solution the right side vanishes. Two independent
derivatives give at least two independent eigenvectors of eigenvalue zero.
A stripe can have
only one independent direction. This argument assumes a differentiable
orbit and a well-defined linearization. On an infinite plane, periodic
derivatives need not be square integrable. The eigenvector statement
applies on the periodic cell or in a function space containing these
derivatives. It does not cover pinned boundaries or a fixed spatial
drive. It makes no prediction about other eigenvalues.

## Restoring the projection by averaging

For the grid approximation \(F_p\), average over a square array of
sub-grid offsets using \(s=2\pi(a,c)/(mp)\) for \(0\le a,c<m\).
Then

\[
\frac{1}{m^2}\sum_s T_{-s} F_p(T_s u)=F_{mp}(u).
\]

Each shifted grid supplies one residue class of the finer grid.
Translating the output back supplies the Fourier phase at the shifted
sample coordinate. Together these terms give exactly the trapezoidal
sum at \(mp\) points per axis. The retained band is odd and contains
no Nyquist ambiguity. Differentiating gives the same identity for the
Jacobian acting on any retained perturbation. Continuous uniform
averaging over one sampling step in each axis gives the exact
projection \(F\). Any finite offset count can still have aliases.

The [script](../tools/bressloff_neutrality.py) shifts the original
field and both derivative vectors, evaluates each 198-grid equation
and Jacobian, and translates back. A separate direct calculation
uses a single dense grid in batches of orientations. We keep the
396-sample field fixed even in the 198-grid control.

| Offsets per axis | Dense samples per axis | Averaged equation RMS | Relative translation action | Largest RMS discrepancy |
|---:|---:|---:|---:|---:|
| 1 | 198 | 1.73 × 10⁻⁹ | 4.40 × 10⁻⁷ | 2.56 × 10⁻¹⁶ |
| 2 | 396 | 1.06 × 10⁻¹⁵ | 5.33 × 10⁻¹⁴ | 1.94 × 10⁻¹⁶ |
| 3 | 594 | 1.06 × 10⁻¹⁵ | 5.34 × 10⁻¹⁴ | 2.07 × 10⁻¹⁶ |
| 6 | 1,188 | 1.06 × 10⁻¹⁵ | 5.34 × 10⁻¹⁴ | 1.80 × 10⁻¹⁶ |

RMS uses all retained spatial sites and orientations. The relative
action is the larger of the two ratios
\(\|\overline{J}D_j u\|/\|D_j u\|\). It measures the residual of the
zero-rate hypothesis. The final column bounds the largest RMS difference
between averaged and direct forces and their two Jacobian actions,
rounded upward. Four offsets already remove the dominant aliases.
The remaining action is consistent with differentiating the residual
of an approximate stationary field.

## How large could the integration error be?

For the fixed field, let \(c_k\) denote its Fourier coefficients at
one orientation and choose \(w=0.045\). The field is real on the
real torus. Pairing \(k\) with \(-k\) bounds its imaginary part in
the complex strip \(|\operatorname{Im}x_j|\le w\) by

\[
B=\max_{\text{orientation}}\sum_k |c_k|\sinh(w|k|_1).
\]

We measure \(B=1.354\) and maximum coefficient sum \(A=1.998\).
Using \(B<\pi/2\) and
\(f(z)=[\tanh(z-\operatorname{atanh}b)+b]/(1-b^2)\),
the response is analytic there and bounded by
\(M=[\max(1,\tan B)+|b|]/(1-b^2)\).
Indeed, the squared magnitude of \(\tanh(x+iy)\) is
\((\sinh^2 x+\sin^2 y)/(\sinh^2 x+\cos^2 y)\).
Moving the Fourier integral contour by \(w\) in each coordinate
with sign chosen for decay gives
\(|\widehat{f(u)}_k|\le M e^{-w|k|_1}\).

Write \(N=99\), \(r=49\) and \(q=1188\). For any retained index,
the sum over nonzero alias displacements in one coordinate is
bounded by \(a=2e^{-w(q-r)}/(1-e^{-wq})\). In two coordinates the
two axes and the diagonal terms give \(2a+a^2\). Parseval's identity
over \(N^2\) coefficients per orientation yields

\[
\|F-F_q\|_{\rm RMS}\le E=N\|\mu K\|_2 M(2a+a^2).
\]

We bound the kernel norm by the gain times the sum of the local
matrix norm and the largest absolute lateral multiplier. Using the
conservative inputs below gives \(E<1.52\times10^{-19}\).
**This controls exact-arithmetic quadrature only.** Floating-point
errors can be larger.

## What this implies for the two rates

Let \(V=[D_1u,D_2u]\) map coefficient pairs into the retained space
with RMS norm. Its two singular values are about 0.595 and 0.259.
Independence is well resolved. For the exactly integrated projection,
the compressed response slope \(S=P f'(u)P\) is positive definite
on the retained space. The kernel is self-adjoint, so
\(J=-I+\mu KS\) is self-adjoint in the \(S\) inner product.
From the positive slope of the shifted tanh we have
\(\|S^{1/2}\|\|S^{-1/2}\|\le C=\cosh(A+\operatorname{atanh}|b|)\).

Write \(Dg=[D_1g,D_2g]\). The band limit gives
\(\|Dg\|_2\le\sqrt{2}r\|g\|_{\rm RMS}\).
On the two-dimensional span of the translations we obtain

\[
\frac{\|JVa\|_S}{\|Va\|_S}\le
\frac{C}{\sigma_{\min}(V)}
  \left(\|D F_q(u)\|_2+\sqrt{2}r E\right)=R,\qquad a\ne0.
\]

Here \(D F_q(u)\) means the spatial derivatives of the residual
field. We use \(JV=D F(u)\) for the exact projection and bound
\(\|D(F-F_q)\|_2\) by \(\sqrt{2}r E\). By the
min–max principle applied to \(J^2\) in the slope metric, at least
two eigenvalues of \(J\), counting multiplicity, lie in \([-R,R]\).

- Using the measured \(\|D F_q(u)\|_2=2.42\times10^{-14}\)
  gives an indicative radius of \(3.54\times10^{-13}\).
- Suppose the exact inputs satisfy \(A\le2.1\), \(B\le1.4\),
  \(\|\mu K\|_2\le1.2\), \(\sigma_{\min}(V)\ge0.25\) and
  \(\|F_q(u)\|_{\rm RMS}\le10^{-12}\). Substituting
  \(\sqrt{2}r\,10^{-12}\) for the derivative norm and using these
  caps gives a conservative radius below \(1.161\times10^{-9}\).

The measured dense RMS residual was \(1.06\times10^{-15}\).
The [report](../reports/bressloff-neutrality.json) checks the assumed
inequalities in double precision. It does not certify their inputs
with interval arithmetic. Both radii concern the exact spatial
projection evaluated at the supplied field. Neither resolves the
signs, proves a nearby zero of the stationary equation or controls
the error from truncating the field to 99 modes per axis.

## Conditional existence on the retained Fourier band

**The extra hypothesis is a spectral gap.** The
[randomized polynomial test](BRESSLOFF_FILTER.md) provides additional
evidence for this gap under explicit assumptions. At the stored
field \(u\), assume every eigenvalue of the exactly integrated
99-mode, 48-orientation Jacobian on the inversion-even subspace has
absolute value at least \(g=0.001\). Keep the five field and operator
assumptions above. The [396-sample calculation](BRESSLOFF_OVERSAMPLE_STABILITY.md)
found a leading even rate of approximately −0.0015637181. This motivates
the choice of \(g\). It cannot certify a gap for the exact projection.
An iterative solver can miss a mode, and the response alias bound above
controls the residual at one field, without bounding every entry of its
Jacobian.

The saved array is exactly invariant under simultaneous reversal of
both spatial coordinates. Its trigonometric interpolant therefore
belongs to the even subspace. This subspace is invariant under \(F\)
because the kernel commutes with joint inversion and the pointwise
response preserves spatial parity of an even input. The translation
generators are odd. Both \(J(u)\) and the slope metric preserve the
even subspace, where the assumed gap gives an RMS inverse norm bound
\(H=C/g<4185\) by self-adjointness in that metric.

For any retained field difference \(v\), Cauchy–Schwarz on the
\(N^2\) spatial coefficients gives
\(\|v\|_\infty\le N\sqrt{48}\|v\|_{\rm RMS}\).
The scalar response satisfies
\(\sup|f''|=4/[3\sqrt{3}(1-b^2)]\), by maximizing
\(2|y|(1-y^2)\) for \(y=\tanh(z-\operatorname{atanh} b)\).
Since the exact Fourier projection has norm one, the Jacobian is
Lipschitz in RMS norm with constant
\(L=1.2 N\sqrt{48}\sup|f''|<634\).

On the closed even ball \(\|v\|_{\rm RMS}\le\rho=10^{-8}\), consider
the map \(G(v)=v-J(u)^{-1}F(u+v)\) with the inverse restricted to
that subspace. With \(\epsilon=10^{-12}+E\) using the conservative
quadrature bound, the mean value and Taylor estimates give

\[
\operatorname{Lip}(G)\le HL\rho<0.027,\qquad
\|G(v)\|_{\rm RMS}\le H(\epsilon+L\rho^2/2)<4.32\times10^{-9}.
\]

Thus, **if the hypotheses hold**, the map has a unique fixed point
in the even ball, giving \(F(u+v)=0\). The derivative pair there
has smallest singular value at least
\(0.25-\sqrt{2}\,49\rho>0.249999\). The two independent translation
directions consequently have exactly zero growth at that solution.
Uniqueness is restricted to the even ball. Translating the solution
generally leaves this subspace. This argument proves neither spectral
stability of the remaining modes nor persistence as the cutoff grows.

## Reproduce

Use the restart array from the [sampling study](BRESSLOFF_OVERSAMPLE.md)
in a directory or in the root of the field ZIP. NumPy and SciPy are
required. Inputs and outputs are generated model data.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_neutrality.py --states Figure38-oversampling-fields.zip --out replay/neutrality.json
python -m unittest discover -s tools -p "test_bressloff_neutrality.py"
```

Compare the bounds, orders of magnitude and residuals across
numerical libraries. Roundoff-level values can change.
