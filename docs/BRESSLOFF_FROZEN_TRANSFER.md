# Figure 38 · Separating field correction from spatial truncation

The weak-shift diagnostic changes sign twice when moving from N243 to N279.
The [four evaluations](../reports/bressloff-frozen-transfer.json) use the
same 837 × 837 response grid, 96 orientations, and 2,617 aperture nodes.
Each step changes a single input. The first and last values reproduce the
[earlier rates](BRESSLOFF_ANGULAR_POLISH.md) to within 10⁻¹³.

| Stationary field used | Test vector | Response band | Growth quotient |
|---|---|---|---:|
| N243 | N243 | N243 | −3.88474 × 10⁻⁷ |
| N243 held fixed | N243 | N279 | +1.88254 × 10⁻⁶ |
| N279 corrected | N243 | N279 | −3.00652 × 10⁻⁵ |
| N279 corrected | N279 | N279 | −3.87913 × 10⁻⁷ |

For a centered Fourier vector v extended by zero, compute z = P S v.
Here S multiplies by the response derivative at the specified field, P
retains a square of frequencies and D is the shifted connectivity. The
quotient is μ⟨z,Dz⟩/⟨v,z⟩ − 1. Its sign is opposite to the sign of the
[response energy](BRESSLOFF_OMITTED_MODES.md). Restricting only the
response product in the first row leaves the denominator unchanged.

The old direction gains a positive trial value when only the response
band widens. The original field need not be stationary at N279.
Correcting the field changes this same trial by more than the entire
distance to zero. Replacing the direction then brings the quotient
back near zero. This illustrates why a frozen-field calculation alone
cannot settle stability of the corrected equilibrium. The middle two
numbers are trial values. Neither has a verified eigenvector residual.

## Reproduction

```powershell
python tools/bressloff_frozen_transfer.py --fields Figure38-115 --vector Figure38-116/angular_polish/tight-243.npy --out replay/frozen-transfer.json
```

The neighboring file `tight-279.npy` is read from the same directory.
All four inputs are checked against the hashes from the polished solves.
The test uses the fixed oblique Bloch shift in the report. It gives no
uniform error bound over shifts or spatial and angular resolutions.
