# Bressloff translation moment audit

This study is an independent, bounded arithmetic replay of the stored N21,
N27, and N33 weighted translation reports. It does not modify the project
implementation and does not load fields, solve linear systems, or compute
eigenvalues.

For a unit lattice direction, the physical shift obeys
`||v|| <= Q sqrt(3/2)`. At aperture orientation `phi` and Gauss node `t`,
`|du| = ||v|| |cos(phi + pi*t/3 - theta)|`. We use `|cos|^p <= cos^2`
for `p=3,4` and average over the aperture.

The production schedule gives orders 188, 242, and 297 for N21, N27, and
N33. N33 happens to equal `9*n`; that equality is incidental, since the
schedule is selected by its analytic tolerance search and N21/N27 are 1
below `9*n`.

For `alpha = 2*pi/3`, the maximum over shifts of the continuous
uniform mean of the squared cosine is `1/2 + sin(alpha)/(2*alpha)`.

Each Gauss rule integrates the degree-20 Taylor polynomial for
`exp(i*alpha*t)` exactly. The remainder on [-1,1] has modulus at most
`R = alpha^21/21!`. The integral and the positive quadrature sum each
have total weight two. Their difference on the remainder is at most
`4R`. The normalized squared-cosine mean includes a factor of one quarter,
so adding `R` to the continuous maximum bounds the discrete mean.
This gives an exact-arithmetic upper bound below `0.7067483357833`.
An assumed floating-point allowance of `1e-12` keeps the bound below
`0.706748335785`. The calculation uses the conservative factor `0.71`.

The same conservative factor is applied only to the global smooth-symbol
third- and fourth-derivative bounds `l3` and `l4`. The zero-point `l1` and
`l2` coefficients, the separate tail term `tau`, tensor terms, stored gap,
and the original absolute Weyl denominator are unchanged. The resulting
Schur rows are recomputed from the stored constants, including the fourth
order trial loss and all affected remainder terms.

The report records whether any stored row changes sign or becomes internally
inconsistent. Common-radius rows use the constants from their own N grid.
The regression test also replays reversed input order. Each positive row
is conditional on the supplied finite-grid estimates. Stability in the
continuum and calibration remain open.

## Replay

From a project root containing the three reports:

```text
$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
python tools/bressloff_translation_moment.py --n21 reports/bressloff-translation-weighted.json --n27 reports/bressloff-translation-27.json --n33 reports/bressloff-translation-33.json --out reports/bressloff-translation-moment.json
```

The CLI uses only relative report paths by default and emits public-safe
metadata flags. The three input hashes are LF-normalized guards for the
stored generated reports.
