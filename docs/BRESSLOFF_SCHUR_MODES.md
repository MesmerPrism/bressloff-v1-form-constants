# Figure 38 · A frequency-weighted test on the translation plane

At the sampled nonzero Bloch shift, both retained fields give a positive
lower bound on the Schur form for **every complex combination** of the
two projected translation directions. The minimum uses the squared
Euclidean norm of the low projection as its denominator.

| N | Lower bound on plane minimum | Upper bound | Largest weighted penalty | Largest scalar penalty |
|---|---:|---:|---:|---:|
| 243 | 1.03117289 × 10⁻⁶ | 1.03117295 × 10⁻⁶ | 5.93 × 10⁻¹⁴ | 6.49 × 10⁻¹⁴ |
| 279 | 1.03077638 × 10⁻⁶ | 1.03077647 × 10⁻⁶ | 1.03 × 10⁻¹³ | 1.14 × 10⁻¹³ |

Each field has 48 orientation channels. A separate spatially constant
first angular cosine also gives a positive margin. It is tested separately
from the plane. These numbers measure response-form energy. Decay rates
of the full operator use a different metric and may be closer to zero.

## Construction

Let S denote the positive compressed response slope on the 3N grid. For
each spatial derivative t of the saved field use z = S t. In Fourier
coordinates compute Cz = t − μD z for C = S⁻¹ − μD. This retains complex
values at the shifted wavevectors and uses the full high part of z.
For the matrix Z of trial columns take the low square |i|, |j| ≤ 99 and
its complement H within the retained band. Define

    G = Z_L* Z_L,  E = Z* C Z,  B = (C Z)_H.

Completing the square over all high components gives the compressed Schur
form E − B* C_HH⁻¹ B. Since C_HH ≥ Γ > 0 its generalized eigenvalues
in G lie between those of E − B* Γ⁻¹ B and E in the same metric. Each
diagonal entry of Γ is 1 − bias² minus μ times an upper bound on the
connectivity at that radius. The bound adds 1.00000001 for the local
operator, the [aperture tail](BRESSLOFF_JOINT.md), the integration
schedule error and 0.2 exp(−50) for omitted kernel terms. The scalar
comparison replaces Γ by its smallest entry times the identity.

The [report](../reports/bressloff-schur-modes.json) includes the
conditioning, Hermitian defect, and both ordered bounds. Tests compare
against direct elimination on a complex Hermitian example. Floating-point
errors are outside the estimates. The remaining low directions and their
mixed terms with this plane are uncontrolled. The [96-channel calculation](BRESSLOFF_RATE_BUDGET.md)
tests a different projection with integration allowances.

## Replay

Use the generated wider-field archive with the recorded SHA-256 digest.
The script checks its hash before extraction.

```powershell
python tools/bressloff_schur_modes.py --fields Figure38-wider-fields.zip --out replay/schur-modes.json
python -m unittest discover -s tools -p test_bressloff_schur_modes.py
```
