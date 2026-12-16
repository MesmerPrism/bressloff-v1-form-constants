# Figure38-123 exchange refinement (1.23)

This bounded study tests finite-cutoff exchange leakage on the positive unequal
arm at the two verified N31 gains alpha=8 and 10.  It uses only the saved N31
fields from `Figure38-117/positive_match/` and the repository
`reports/bressloff-positive-even.json` gain records.  N37 and N45 are corrected
from centered Fourier-padded N31 fields at the exact same excess gain.

The physical exchange is evaluated after centered inverse FFT as

`R u[i,j,k] = u[i,(-i-j)%N,(-k)%M]`.

Each state records 3N and independent 5N stationary controls, two leading
inversion-even rates, exact 5N `Padded.derivative` residuals, field and physical
eigenvector exchange residuals, Fourier truncation leakage, the normalized
commutator `||J R v - R J v||/||v||`, normalized XYZ projections, adjacent
padded overlaps, and equal-gain relative rate changes.  In each mode,
`even_residual = ||v-Rv||/||v||` and `odd_residual = ||v+Rv||/||v||`.
The requested growing-vector quantity is the leading mode's `odd_residual`; the
requested decaying-vector quantity is the second mode's `even_residual`.
The commutator uses the unprojected physical 5N `Padded.derivative` on both `v`
and `Rv`; no inversion-sector or translation projection is applied.

Measured requested defects are:

| alpha | N | field defect | growing `||v+Rv||/||v||` | decaying `||v-Rv||/||v||` |
|---:|---:|---:|---:|---:|
| 8 | 31 | 3.736e-7 | 2.336e-6 | 3.263e-6 |
| 8 | 37 | 3.755e-8 | 3.043e-7 | 5.361e-7 |
| 8 | 45 | 2.234e-9 | 1.950e-8 | 3.095e-8 |
| 10 | 31 | 3.994e-6 | 2.750e-5 | 5.519e-5 |
| 10 | 37 | 6.488e-7 | 5.588e-6 | 1.375e-5 |
| 10 | 45 | 7.186e-8 | 6.662e-7 | 1.505e-6 |

The parent alpha=10 defects therefore shrink at N37 and N45.  The maximum stationary
residuals were below 1.29e-14 at 3N and 1.28e-14 at 5N.  The largest exact 5N rate residual is 8.334e-12, below 1e-10.  Actual
N37-to-N45 padded overlaps are recorded for both gains (approximately
`[1.000000, 1.000000]` in the generated report).  These are sampled
finite-grid diagnostics only and do not establish a global symmetry, branch
connection, or stability result.

Run from the repository root with the archived fields available.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_exchange_refinement.py --input-base . --repo-tools tools --positive-even-report reports/bressloff-positive-even.json --out-dir Figure38-123/exchange_refinement --out reports/bressloff-exchange-refinement.json --status Figure38-123/exchange_refinement/status.txt --pause-marker Figure38-123/PAUSE
```
