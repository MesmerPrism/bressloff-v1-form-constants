# Bressloff Figure 38 translation window

This is the 1.22 zero-centred N15/M96 finite-form diagnostic. It is separate
from the one-ray `translation_expansion` study. The analyzer uses the verified
N15/M96 field and the prior spectrum, Schur-gap, and Schur-window JSON files as
immutable inputs.

## Method

`tools/bressloff_translation_window.py` computes the ordinary H(0) low
two-dimensional eigenspace, retaining its measured nonzero intercept and
subspace residual. Shift derivatives use the complete native signed Fourier
columns `k*FFT(u)` and all 96 orientation channels. The quadratic block includes
both cross terms and the complementary relaxation obtained by CG solves on the
orthogonal complement.

The trial transform is `V=U-r W(d)`, where each actual projected solve uses
`(P H(0) P + U U^T) W_i = P H_i U`. With `E=P H V`, the congruence Schur
block is `V^T H V - E^T(PHP)^(-1)E`; the measured basis and solve defects are
retained. Its quadratic coefficient is assembled as
`K(d)=A+B cos(2 theta)+C sin(2 theta)` and sampled on 65,536 doubled-angle
points, with a spectral Lipschitz loss over the unsampled angular cell. No
scalar multiple is substituted for this matrix circle.

The complement lower bound is
`c(b)=g-e0-tau-b*l1-b^2*l2/2-b^3*l3/6`, with the required symmetrized
projected-max Weyl ordering checked before the solve. The WIDER tail is
`tau=0.4 exp(-50) MU upper^2`; it is subtracted from `c`, and contributes
`tau*v(b)^2/a^2` to the normalized `V^T H V` loss and `tau*v(b)/a` to `E/r`.

For the sharp third bound, the scalar maximum is
`gs=max |t(3-t^2) exp(-t^2/2)|=1.38011904616`, at
`t^2=3 - sqrt(6)`. The other stationary value at `3 + sqrt(6)` gives
a smaller magnitude. The difference bound is `28*gs`, followed by
`0.1*sum(weights)=0.2` and `(Q sqrt(1.5))^3`, giving the measured
`l3=14.289174897474515` after `MU*upper^2`. The normalized lower coefficient
uses
`(min(0,lambda_min(A0))-5e-12)/a^2 - ||L||/a + k - loss - (E/r)^2/c(b)`.

The calculation bounds the inverse on the complementary subspace by
`1/c(b)` throughout the annulus. With `w` an upper bound on the norm of
`W(d)` and `v = sqrt(1+b² w²)`, the normalized coupling is bounded by
`e0/a + e1 + b(l1 w + l2 v/2) + b² l3 v/6 + tau v/a`.
Here `e0` is the residual of the low subspace at zero and `e1` measures
the first-order residual after the complementary solves. The positive
inner radius keeps the terms divided by `a` finite.

## Result

The complete 65,536-point angular enclosure and fourteen independent endpoint
checks ran successfully. The measured ordinary low-block intercept is not
treated as exact neutrality. For `[a,b]=[0.0001,0.0005]`, the report gives

- positive relaxed curvature `k = 0.004151293238367083`;
- `l3 = 14.289174897474515` and `tau = 7.680992548778017e-23`;
- complement lower bound `c(b) = 0.002562795324549855`;
- normalized lower coefficient `0.0005119358156444931`;
- implied conditional minimum `5.119358156444931e-12`.

The wider and tighter tested annuli are also retained in the JSON. All qualify;
their documented union is `[0.00007,0.0005]`, with primary conditional annulus
`[0.0001,0.0005]` in native shift units. Every sign and rate here is a
conditional finite-grid observation, not a full eigenvalue minimum.

Direct solves in seven directions gave minimum ordinary eigenvalues
between `4.14e-11` and `2.06e-10` at radius 0.0001, and between
`1.04e-9` and `5.16e-9` at radius 0.0005. The largest eigenpair
residual over both sets was below `8e-14`. These checks sample the
two endpoints of the primary annulus. The angular enclosure and the
radial bounds supply the evidence between samples.

## Reproduction

From the repository root, with one BLAS thread:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_translation_window.py `
  --field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --spectrum reports/bressloff-schur-spectrum.json `
  --gap reports/bressloff-schur-gap.json `
  --window reports/bressloff-schur-window.json `
  --work Figure38-122/translation_window `
  --out reports/bressloff-translation-window.json `
  --pause Figure38-122/PAUSE
```

Unit tests:

```powershell
$env:PYTHONPATH='tools'
python -m unittest tools/test_bressloff_translation_window.py
```

## Limits and metadata

- `calibration_claim_allowed=false` and `stability_claim_allowed=false`.
- Scope is finite N15/M96, the supplied sampled field, and the reported
  finite-radius controls; there is no exact-zero, continuum, or global claim.
- The derivative/Weyl/Schur bounds are rigorous-in-form for the stated finite
  inputs, but this is not interval arithmetic and is not a continuum proof.
- Prior field and LF/CRLF-normalized report hashes, ordered spectrum,
  parameters, and window-certificate ordering are checked before solving.
- The assumed `5e-12` floating budget is recorded but not independently
  verified.
- Equilibrium error, quadrature transfer, spatial tails, and discretization
  transfer beyond the locked inputs remain outside scope.
- The generated report contains summary metrics only and no private source
  material.
