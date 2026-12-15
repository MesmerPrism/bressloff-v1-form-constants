# Figure 38 · Coupling-norm witness

This follow-up tests the remaining scalar Schur possibility using the actual
response-variable cross block

```text
P_H M^(-1) P_L,       C = M^(-1) - μD.
```

It uses the hash-checked corrected WIDER 48-channel fields at `N=243` and
`N=279`, the native weak oblique shift
`(0.009003755154396532, 0.004017676080134898)`, and low cutoff
`|i|,|j|<=99`.

## Streamed lower bound

For each field, the input is a unit-norm spatial plane wave at retained corner
`(99,99)` in one angular channel. Since `M^(-1)` is pointwise multiplication,
the high-block output is obtained from the Fourier coefficients of the actual
sampled inverse slope. The script processes one angular channel at a time on
the `3N` response grid; it never forms a dense operator or stores all slope
channels.

The frequency convention uses signed `np.fft.fftfreq` indices, with high modes
defined by `abs(index)>99`. The positive plane wave shifts inverse-slope
coefficients by `(+99,+99)` with periodic wrap. Direct multiplication of the
plane wave agrees with this shifted-coefficient calculation to below
`9e-14`.

The sampled slope is exactly the tail-control definition: Fourier-lift each
archived field channel to `3N`, evaluate the finite-bias response derivative,
then invert that positive sampled slope. This is a finite sampled-field
operator diagnostic, not a projected Euclidean slope surrogate.

## Same-metric low upper bound

For the low-block upper bound, use the constant periodic spatial harmonic at
index `(0,0)` and angular vector `cos(2*pi*j/48)`. The finite-even local
Rayleigh quotient is `1` by normalization. The actual WIDER aperture symbol
at the native shift has a nonnegative lateral symbol. The inverse-slope term
uses the actual spatial mean of `1/slope` in each angular channel, weighted by
the squared cosine components. A schedule-bound allowance is subtracted from
the lateral Rayleigh quotient, making the resulting low value an upper bound.

| field | coupling lower bound | low-margin upper bound | finite-gap penalty lower bound | uniform-gap penalty lower bound |
|---:|---:|---:|---:|---:|
| 243 | 0.135264881 | 0.215001720 | 6.84890130 | 6.05908932 |
| 279 | 0.135264780 | 0.215001819 | 6.84889120 | 6.05908034 |

The finite-rule penalties use the per-field tail-control gaps. The uniform
penalties use the continuous-aperture 48-channel tail-envelope gap
`0.0030196927276070484`, with fixed sampled slope bounds. These are separate
assumptions and are not conflated.

For comparison, a scalar screen could close only if coupling were below
approximately `0.02397` with the finite gap or `0.02548` with the uniform
gap. The explicit unit-vector lower bound is about `0.1353`, so the true
global coupling norm is already too large for either scalar screen when paired
with this low-margin upper bound. This is a sufficient-condition obstruction,
not evidence of physical instability.

## Hashes, limits, and next step

Archive bytes were checked against the WIDER, tail-control, and tail-trial
field hashes for both cutoffs. The result remains finite-field,
fixed-direction, fixed-48-channel, fixed-aperture, and based on one coupling
witness plus one low witness. It does not certify the full operator norm,
continuum behavior, or instability. `calibration_claim_allowed=false` is
recorded in the report.

The next discriminating step is a certified nonuniform coupling estimate or a
full interval Schur complement in the same response metric. Improving only
the low-block estimate cannot close this scalar screen.

## Reproduction

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_coupling_witness.py `
  --states Figure38-wider-fields.zip `
  --out replay/coupling-witness.json
python -m unittest discover -s tools -p 'test_bressloff_coupling_witness.py'
git diff --check -- tools/bressloff_coupling_witness.py `
  tools/test_bressloff_coupling_witness.py reports/bressloff-coupling-witness.json `
  docs/BRESSLOFF_COUPLING_WITNESS.md
```
