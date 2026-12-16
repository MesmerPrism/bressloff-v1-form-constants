# Figure 38 · Does the Fourier cutoff affect the reflection test?

At 1.719946% above onset the two [shape modes](BRESSLOFF_EXCHANGE_REFINEMENT.md)
on the unequal X > Y arm are almost symmetric or antisymmetric under
the exchange of Y and Z. We changed the set of Fourier frequencies
to test how much the cutoff affects that measurement. Gain, the
31-site spatial grid, 48 orientations, bias and kernel stayed fixed.

## What changes when we keep reflected pairs together?

The square cutoff keeps 961 spatial frequencies. The reflection sends
a frequency pair (i, j) to (i − j, −j), which can land outside the
square. Requiring |i − j| ≤ 15 keeps 721 frequencies, each with its
reflected partner. We corrected the stationary field separately in
each space and solved for the two leading inversion-even modes.
The solver allowed either reflection symmetry. Only after the solve
did we compare each physical mode v with its reflection Rv.

| Perturbation | Square defect | Paired defect | Rate on paired set | Rate change |
|---|---:|---:|---:|---:|
| Growing, ‖v + Rv‖ / ‖v‖ | 2.75 × 10⁻⁵ | 2.39 × 10⁻¹² | +0.002658206 | −5.95 × 10⁻¹² |
| Decaying, ‖v − Rv‖ / ‖v‖ | 5.52 × 10⁻⁵ | 4.40 × 10⁻¹² | −0.004854899 | −3.04 × 10⁻¹¹ |

At this gain, retaining reflected pairs reduces the symmetry defects
by seven orders of magnitude. The signs of the two rates persist.
The relative norm of J Rv − R Jv drops from at most 5.07 × 10⁻⁶
to below 1.4 × 10⁻¹³ for these vectors.

## Which equation did we solve?

R acts on physical indices by (i,j,k) ↦ (i,−i−j,−k) with periodic
indices. Let P combine the Fourier cutoff and spatial inversion-even
projection. The Newton correction uses I − P K D P, with K including
the gain factor and D the response derivative. On both retained spaces
the maximum stationary residual stays below 1.51 × 10⁻¹⁴ at 3N and 5N
response sampling. The projected eigenpair residuals stay below 10⁻¹⁵.

Testing the paired solution in the larger square space leaves a
stationary residual of 3.24 × 10⁻⁷ and eigenpair residuals of
1.96 × 10⁻⁶ and 3.71 × 10⁻⁶. Those errors measure the effect of
the discarded frequencies. This one comparison does not establish
the symmetry of every solution or the continuum limit.

## Reproduction

Use the generated N31 seed from Figure38-117. The [report](../reports/bressloff-exchange-mask.json)
records its hash and the hashes of both corrected fields.

```powershell
python tools/bressloff_exchange_mask.py --input-base . --project-tools tools --work-dir Figure38-123/exchange_mask --status Figure38-123/exchange_mask/status.txt --out reports/bressloff-exchange-mask.json --pause-marker Figure38-123/PAUSE
python -m unittest discover -s tools -p test_bressloff_exchange_mask.py
```
