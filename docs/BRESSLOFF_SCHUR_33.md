# Figure 38 · Separating the third decay rate on the 33-site grid

At zero shift the corrected 10% pattern has two nearly neutral modes.
We repeated the [27-site test](BRESSLOFF_SCHUR_27.md) on 33 × 33
spatial sites with 96 orientations. In the decay convention a positive
eigenvalue of −J means damping.

| Third decay rate | Estimate |
|---|---:|
| Conditional lower bound | 0.00130633743 |
| [Direct calculation](BRESSLOFF_GAP_SCAN.md) | 0.00151027284 |
| Three-vector Ritz upper bound | 0.00151035139 |

The independently measured rate falls inside this interval. Both
endpoints are positive. The first two Schur eigenvalues have magnitude
below 3 × 10⁻¹³, inside the estimated numerical error of 2.78 × 10⁻¹¹.
Their signs remain unresolved. The result concerns one finite grid at
zero shift. It leaves open the behavior at nonzero shifts and in the
continuum.

## Calculation

We evaluated the response slope at fivefold sampling and used the
[Fourier product](BRESSLOFF_SCHUR_FFT.md) to apply it on the retained
band. Each site contributes two angular directions to the reduced
problem. Removing the complementary directions by a Schur complement
required 2,178 conjugate-gradient solves. The largest relative residual
was 4.96 × 10⁻¹², rounded up. Every residual was below 10⁻¹¹.

The conditional lower bound uses the smaller of the third Schur
eigenvalue after subtracting its error allowance and the coercivity
bound on the complementary block. We divide by the maximum slope and
by (1 + σ)², where σ bounds the norm of the reconstruction from retained
to complementary directions. The estimated norm is 0.04209303, with
an additional residual allowance of 3.92 × 10⁻¹¹.

For the upper bound we lifted three Schur eigenvectors to the full
space and computed the largest generalized Ritz value on their span.
The [report](../reports/bressloff-schur-33.json) includes the spectrum,
the residual budget and the positive metric check. The error estimates
use floating-point arithmetic without interval enclosures.

## Reproduction

Run from the repository root with the generated 1.21 field available.
The work directory holds a binary file of float64 column vectors and
a checkpoint with the source hash, configuration and a digest per
completed column. On restart the program verifies the saved prefix,
solves new columns first and recomputes the projected quantities for
previously solved columns. The compact option reduces the memory
required during this stage. The Gram and eigenvalue calculations have
separate memory checks.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_schur_33.py --source Figure38-121/gap_scan/corrected-n33-5n.npy --work Figure38-124/schur_33 --columns 2178 --compact-columns --out reports/bressloff-schur-33.json
python -m unittest discover -s tools -p 'test_bressloff_schur_33.py'
```
