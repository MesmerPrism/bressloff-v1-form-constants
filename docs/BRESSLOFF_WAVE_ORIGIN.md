# Figure 38-125 wave-origin diagnostic

This frozen-field diagnostic decomposes the compensating `(1,0)` residual at
excess gain `0.06` and bias `0.01`. The operator multiplier is
`mu=h.c["critical_mu"]*(1+0.06)=0.959196895612355`; `0.06` is never used as
`mu`. It uses only the generated field
`Figure38-125/constrained_wave/absent-45.npy`, verified by SHA-256
`b985a071bf1fe73cb1fb078927d976ca17ddc734cd904bdf3c1fc4d726219df0`, and
the generated N99 field `absent-99.npy`, verified by SHA-256
`ccbdd399dad21ddb21980512b7d63698148fa1a50c74587d41a9c00dacb77123`.

The exact pointwise response is split with `t=tanh(u)` into the linear term
`u`, pure quadratic term `b*u²`, higher-even remainder, and nonlinear-odd
remainder. We evaluate the response at 5N and 7N samples per spatial axis
on each retained grid. The `(1,0)` coefficient is obtained by
spatial quadrature and the backend kernel applies
`mu*(rhat @ h.local + rhat*h.diag[1,0])`; the field term `uhat` is subtracted
once in the linear component. Spatial planes are resampled with
`scipy.signal.resample`, and coefficients use forward-normalized explicit 2D
quadrature. Complex orientation vectors and their reconstructed forcing are
recombined and cross-checked at both 5N and independent 7N. No series
truncation is used.

The pure-quadratic coefficient is further split into the exact resonant pair
`2*b*conj(U[0,1]*U[-1,-1])` and the remaining coefficient from streamed
5N/7N padded quadrature. No modular base-grid convolution is used. The YZ
comparison projects the actual `U[0,1]` and `U[-1,-1]` field
coefficients onto the real critical angular vectors at the corresponding
wave indices, then applies the same `mu` and kernel. Report rows
give signed projection on the total forcing, norm ratio, signed critical-X
projection, signed angular k=2 projection, and maximum absolute value. For a
complex angular vector `Q=fft(total, norm="forward")`, the k=2 fraction is
`(|Q[2]|²+|Q[-2]|²)/sum(|Q|²)`; it does not apply one-sided real-FFT doubling.
The signed angular projection uses the same two bins and their two-sided real
inner product. Synthetic tests cover pure `k=2`, pure `k=-2`, real cosine,
and DC/Nyquist/unrelated modes.

At N45 the maximum absolute residual is `0.0004894476732766455`, signed
critical projection `9.335985378541781e-06`, and angular k=2 fraction
`0.998739812655462`. The projections onto the total residual are approximately
`1.689` for the resonant pair, `-0.430` for other quadratic terms,
`-0.190` for higher even terms and `-0.068` for nonlinear odd terms.
Projecting Y and Z onto their critical angular profiles first gives
`1.614` in place of `1.689`. Adding both values would double-count
the same interaction. This decomposition describes a fixed field.

The corresponding N99 angular k=2 fraction is `0.99873912667083`. Both total
complex angular vectors are hard-gated against independently streamed native5
and native7 fields, including the native5/native7 difference, at `1e-12`.

For N45 versus N99, the full complex angular forcing-vector relative L2
comparison uses the N99 denominator and is approximately `5.843e-5`, with
overlap approximately `0.999999999921`. The whole-field comparison resamples
the N45 frozen field to N99 and is approximately `9.671e-4` relative L2, with
the N99 denominator. These are measured resolution comparisons, not general
convergence claims.

Run from a study root containing the two fields and tools. Use a fresh
output path to preserve any existing report.

```text
python tools/bressloff_wave_origin.py --root . --output reports/bressloff-wave-origin.json
```

The tests are self-contained and use a manufactured field/pair:

```text
python -m unittest discover -s tools -p 'test_bressloff_wave_origin.py'
```
