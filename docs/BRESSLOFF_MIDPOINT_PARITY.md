# Figure 38 · Choosing one center for the whole path

A single translation made all five patterns and the four intermediate
fields symmetric under spatial inversion to numerical precision.
The largest relative norm of the odd part was **4.51 × 10⁻¹⁵**, rounded
up. This suggests testing the [interpolated path](BRESSLOFF_MIDPOINT_TUBE.md)
in the inversion-even subspace, where translations do not produce
two nearly singular directions.

## How we fixed the center

For the three spatial indices (1,0), (0,1) and (−1,−1), a translation
by (a,b) adds a, b and −a−b to the respective phases. Let p and q
be the phases of the second and third waves at the central gain.
The translation (p+q, −p) makes those two coefficients real and
positive. It leaves the first wave with the original sum of phases.

We used the same shift of (0.61810329874, −0.30905165066) radians
at every gain. We then checked the full 45 × 45 × 72 fields. With
inversion I acting on both periodic spatial coordinates, the odd
part is (u − Iu)/2. We also differentiated each translated field
along both axes in Fourier space. The even part of each translation
derivative was below 1.27 × 10⁻¹⁴ of its norm.

## Does changing the center affect the equation?

We evaluated the finite stationary equation F with threefold spatial
sampling. Applying the translation T before and after the equation
gave a maximum absolute difference |F(Tu) − T F(u)| below 4.69 × 10⁻¹⁶
across the nine samples. The test matters because sampling a nonlinear
response on a finite grid can break continuous translation symmetry.

Averaging each translated field with its inversion partner left RMS
residuals below 7.2 × 10⁻¹⁷ at the five original gains and below
1.22 × 10⁻¹⁰ at the four intermediate gains. The [report](../reports/bressloff-midpoint-parity.json)
covers these samples only. It leaves open whether the stationary
equation has an exact solution at every intermediate gain.

## Reproduction

Run from the repository root with the generated study folders alongside
the code. The tool checks the digest of the [segment report](BRESSLOFF_MIDPOINT_SEGMENT.md),
the five field files and their metadata. It recomputes all three wave
coefficients at each original gain.

```text
python tools/bressloff_midpoint_parity.py --root . --segment-report reports/bressloff-midpoint-segment.json --out reports/bressloff-midpoint-parity.json
```
