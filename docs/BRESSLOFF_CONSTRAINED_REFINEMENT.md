# Figure 38 · Does the forcing at 10% persist on a finer grid?

At 10% above onset, the [45-site calculation](BRESSLOFF_CONSTRAINED_GAINS.md)
found a nonzero residual when we set the critical projection X to zero.
We repeated the test with 99 sites per spatial axis and the same 48
orientations. Both grids require an external input of the same sign.

| Quantity | 45 sites | 99 sites | Relative change |
|---|---:|---:|---:|
| Unforced X | 0.00383395 | 0.00363415 | 5.498% |
| Residual projected onto X after imposing X = 0 | 1.361789 × 10⁻⁵ | 1.373562 × 10⁻⁵ | 0.857% |
| Orientation RMS of the remaining (1,0) coefficient | 0.000709500 | 0.000710071 | 0.0804% |

The relative changes use the 99-site magnitude as denominator.
Only the orientation RMS meets the 0.1% comparison threshold here.
The two unforced starting fields also have different continuation
histories. These differences measure sensitivity across the two
computations and cannot be attributed entirely to spatial resolution.

## What the constraint measures

The 99-site source is the [corrected restart](BRESSLOFF_OVERSAMPLE_STABILITY.md).
Its two larger amplitudes have negative signs. A half-cell translation
along the second lattice axis aligns them with the positive pair on
the smaller grid. We then correct the stationary field at fivefold
response sampling and use the signed linear response to initialize
the constrained solve.

Write q for the real first critical wave normalized to unit Euclidean
norm. We solve X = 0 and F(u) = λq, where F is the unforced right-hand
side. The compensating external input is −λq. The table gives λX(q)
and the RMS over orientations of a single normalized complex Fourier
coefficient. The [harmonic analysis](BRESSLOFF_CONSTRAINED_HARMONICS.md)
uses the whole conjugate pair for real-field RMS.

The constrained state moved 1.722% in relative L2 norm from the
corrected baseline. Its absolute X error was below 10⁻¹⁷. Subtracting
the same residual λq at fivefold and sevenfold sampling left maximum
defects below 5.4 × 10⁻¹⁴. The unforced maximum was 4.05 × 10⁻⁵.
These two states leave other possible junctions open.

## Reproduction

The [report](../reports/bressloff-constrained-refinement.json)
records the source and output digests. Run from the repository root
with the generated study folders alongside the code.

```powershell
python tools/bressloff_constrained_refinement.py --root . --data-root . --repo-tools tools --output reports/bressloff-constrained-refinement.json --replay
```

For a new solve, use `--solve` and an empty directory for
`--data-root`. Use the same directory for replay. The program checks
available memory before expensive operations. The two float64 fields
together occupy about 7.2 MiB. The solve and replay on the reference
machine produced identical JSON.
