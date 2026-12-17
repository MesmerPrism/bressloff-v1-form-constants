# Bressloff midpoint extension

## Scope

This diagnostic tests whether extra Newton work can resolve the unaligned
arithmetic midpoint of two generated N45 M72 endpoint fields at excess gain
0.01032. The positive and switched fields are averaged without D6 action,
Fourier alignment, or translation before correction.

The correction uses the existing two translation gauges and a maximum of 24
Newton iterations. The report contains summary metrics and field metadata only.
It does not place array data in JSON.

## Measured result

The replay returned native status `converged` after 15 residual evaluations and
passed the tight acceptance flag. The count of 15 is a count of residual
evaluations recorded by the corrector. It is not treated as a claim of 15
updates. The comparison point at `history[12]` is the merit after twelve
successful updates when that history entry exists.

The initial residuals were as follows.

| Response grid | Residual |
| --- | ---: |
| 3N | 0.00149360119370463 |
| 5N | 0.00149360119370465 |
| 7N | 0.00149360119370464 |

The merit at the twelfth comparison point was `1.7204095745238e-8`. It matched
the historical comparison metric formed from the terminal 3N residual and the
translation gauge. All twelve recorded GMRES codes succeeded.

The final translation gauge was `1.21752109262518e-14`.

| Quantity | Value |
| --- | ---: |
| 3N residual | 3.33066907387547e-16 |
| 5N residual | 3.60822483003176e-16 |
| 7N residual | 4.71844785465692e-16 |
| Independent 3N residual | 3.60822483003176e-16 |
| Independent 5N residual | 3.88578058618805e-16 |
| Independent 7N residual | 3.88578058618805e-16 |

The triad magnitudes were
`[0.00108143255546027, 0.0640215263506639, 0.0640215263506669]`.
The invariant phase was `-1.50605603843253e-13`.

The full D6 plus translation intervals were as follows.

| Endpoint orbit | Relative interval |
| --- | --- |
| Positive | [0.5339629568213743, 0.5339629568353229] |
| Switched | [0.5546348626830998, 0.5546348626947597] |

The accepted field has SHA-256
`013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3`.

## Interpretation

The corrected field is separated from both tested endpoint orbits under the
reported finite D6 plus translation bounds. This is evidence about the tested
finite-grid field and its endpoint distances.

It does not establish a globally new solution branch. Newton convergence from
one initial seed does not prove uniqueness, global separation, or a continuous
stationary path between the endpoints. Amplitudes and Newton trajectories are
not used as branch membership tests.

Alignment is a distinct initial-seed experiment. It changes the starting field
before averaging and can lead to a different Newton basin. Its results are
described in the [aligned midpoint diagnostic](BRESSLOFF_ALIGNED_MIDPOINT.md).

## Reproduction

Run from the package root with the generated Figure38-119 inputs available at
the relative input location below.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_midpoint_extension.py --repo-root . --input-dir Figure38-119/branch_angular --validated-report reports/bressloff-branch-angular.json --historical-report reports/bressloff-branch-zero.json --out reports/bressloff-midpoint-extension.json --field-out Figure38-125/midpoint_extension/unaligned-24.npy --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE
```

The field destination must be a fresh `.npy` path. Existing files are not
overwritten. The report records only the field basename and digest.
