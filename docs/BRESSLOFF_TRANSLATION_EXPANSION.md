# Bressloff translation expansion

This is a finite N15/M96 physical-coordinate diagnostic in two parts. The
existing weak-shift local check is retained. A second expansion is centered at
zero and follows the positive unit direction of the confirmed weak shift. It
uses the corrected 1.20 5N field and the complete 450-value Schur spectrum.
The 1.21 Schur gap and weak-window reports are prior controls. They are read as
evidence and are not regenerated here.

## Method

The base point is

```text
h0 = (0.009003755154396532, 0.004017676080134898)
```

The ray is `h0 - t*h0/||h0||` in the Euclidean metric of the native WIDER
shift coordinates. Ordinary physical `H` is diagonalized with deterministic
`eigsh`, `which=SA`, `k=4`, and `ncv=48`. The first two vectors form an
orthonormal basis `U`.

The implemented Gauss multiplier is differentiated analytically. If `u` is
the quadrature argument, the first scalar derivative is
`-u exp(-u^2/2) + 9u exp(-9u^2/2)`. The second is
`(u^2-1) exp(-u^2/2) + 9(1-9u^2) exp(-9u^2/2)`. These are integrated with the
same `roots_legendre` rule used by the WIDER symbol. Centered probes check both
derivative orders.

The first derivative is projected into the two-mode block and relaxed through
the positive orthogonal complement by conjugate-gradient solves. The resulting
second derivative is

```text
A2_eff = U^T H2 U - U^T H1 C^-1 H1 U - transpose
```

where `C` is `P H P` on `U`-perpendicular vectors. Direct full-H `eigsh`
controls are replayed at five points on the weak-to-zero local ray and at
fractions `0`, `1/64`, `1/16`, `1/4`, `1/2`, and `1` of the full weak-shift
distance from zero.

At zero, the exact translation plane is formed from raw signed `k_x FFT(u)`
and `k_y FFT(u)` columns with all 96 orientation channels. The common `i` is
removed before QR. Its overlap singular values with the two ordinary low
vectors are `1.0000000000` and `0.999999999999995`. The two direct `H(0)`
residuals are `1.40e-12` and `1.48e-12`. For contrast, the earlier restricted
exceptional-harmonic plane had overlap near `0.9995` but residual near
`1.6e-2`, so it is not used as the exact translation plane. The zero-centered
projected first derivative in the weak-shift direction has norm `2.24e-17`,
consistent with inversion cancellation at floating-point scale.

The zero ordinary intercept is not treated as exact equality. Its projected
values are `-1.93528083414e-13` and `6.16567814006e-15` with baseline residual
`8.05e-16`. The relaxed zero-centered quadratic coefficient is

```text
[[0.00806894333349, 0.00782271877100],
 [0.00782271877100, 0.02019541649382]]
```

## Findings

The generated report records the exact values. Key results are

- baseline ordinary eigenvalues `4.11785051276e-7` and `2.33577674355e-6`
- baseline physical residual `8.36e-16`
- complement gap `2.83319602199e-3`
- maximum relative complement solve residual `9.34e-11`
- first-derivative finite-difference error `2.98e-10`
- second-derivative finite-difference error `1.12e-6`
- conservative ray radius after `0.8` slack `3.51545883630e-6`

For the zero-centered problem, the complete zero Schur spectrum gives the
ordinary third value `2.83399218459e-3`. After taking the minimum with the
zero high-block bound `0.07449915937`, its reported error, and the Schur-gap
lifting norm upper bound `0.04207528160`, the Weyl-transferred complement
lower bound is `2.60975930301e-3`. The approximate-basis allowance is
`8.05e-16`. The projected maximum is
`6.17e-15`, so the required ordering condition is satisfied. A raw constrained
full-H `eigsh` gap is recorded only as a diagnostic and is not used as a lower
bound.

At the reported endpoint the predicted slow eigenvalues are
`4.11491367993e-7` and `2.33411145389e-6`. The direct values are
`4.11491368023e-7` and `2.33411145389e-6`. The other two direct eigenvalues
remain near `2.83319602199e-3` and `5.08519939659e-3`.

The radius is a conditional finite-sampled model interval. No third-shift
derivative envelope is promoted to a positivity certificate. The direct
controls therefore validate the local expansion but do not replace a proof.
The small baseline residual is retained explicitly and all error divisions use
a positive numerical floor. The WIDER implementation trims `|u|>10`. Its
additive two-endpoint allowance is `0.4 exp(-50)`, recorded in the JSON report.
Untrimmed and trimmed symbols are not conflated.

For the scalar Gaussian, the exact third derivative is
`t(3-t^2) exp(-t^2/2)`. Checking zero, both stationary values
`t^2=3-sqrt(6)` and `t^2=3+sqrt(6)`, and the limiting tail gives
`gs=1.38011904616`. The rate-three component contributes a factor `3^3`, so
the difference envelope is `28 gs`. Since the WIDER weights sum to two and a
unit native direction has `|du| <= Q sqrt(1.5)`, the angular diagonal bound is
`0.1*2*28*gs*(Q sqrt(1.5))^3 = 14.35243882141`. Multiplication by
`MU*upper^2` gives the H envelope `14.28917489747`. An independent dense
scalar grid regression checks the stated `gs` value. At the full weak-shift
distance the resulting direct Taylor remainder scale is `2.28e-6`. A uniform
resolvent-difference bound for the relaxed complement term over the full
interval was not established. The zero-centered results therefore provide
sampled consistency and a Weyl ordering check, not a certified nonzero
neighborhood bound.

There is no stationary, translation-neutrality, continuum, calibration, or
global stability claim.

## Reproduction

Run from the repository root with one BLAS thread

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_translation_expansion.py `
  --field Figure38-120/schur_spectrum/corrected-n15-5n.npy `
  --spectrum reports/bressloff-schur-spectrum.json `
  --work Figure38-122/translation_expansion `
  --out reports/bressloff-translation-expansion.json
python -m unittest tools/test_bressloff_translation_expansion.py
```

The report is generated data only. It sets
`calibration_claim_allowed=false` and `stability_claim_allowed=false`.
