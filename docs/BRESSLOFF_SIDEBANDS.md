# Can longer disturbances disrupt the two-wave pattern?

**We found no growing disturbance in the additional modes tested.** This result applies to a particular steady pattern in the centered orientation field at 1.2% above onset. It matters because a pattern can be stable on a single periodic cell yet break up when adjacent cells can move relative to one another.

The [single-cell calculation](BRESSLOFF_TWOMODE.md) supplies the stationary solution on a 120° lattice. The [new calculation](../tools/bressloff_sidebands.py) repeats that solution and measures growth rates for perturbations with different phases in neighboring cells. The [report](../reports/bressloff-sidebands.json) includes all sampled rates and numerical residuals. The [separate noise study](BRESSLOFF_DOMAINS.md) tests which solutions emerge from small random starts.

## Results

Each entry is the largest eigenvalue, in inverse model time units, among disturbances newly allowed by the repetition. For each size we tested every phase combination outside the original periodic cell. The least damped sector always had indices (1, 1) or its complex conjugate.

| Repetition | Odd | Even |
|---|---:|---:|
| 2 × 2 | −0.00218520 | −0.00236742 |
| 3 × 3 | −0.00170326 | −0.00172099 |
| 4 × 4 | −0.00115425 | −0.00110138 |
| 5 × 5 | −0.00079495 | −0.00073926 |
| 6 × 6 | −0.00057116 | −0.00052441 |
| 7 × 7 | −0.00042725 | −0.00038922 |
| 8 × 8 | −0.00033055 | −0.00029935 |

The calculation uses 12 × 12 spatial sites per cell and 24 angular samples. Each parity requires 104 sector calculations across the seven sizes after conjugate pairing. Some fractions recur across sizes. The leading sector for each size was checked again at 12 × 12 with 48 angles, and at 16 × 16 and 20 × 20 with 24 angles. The largest absolute change in these rates was below 4.6 × 10⁻⁶. All leading signs persisted. The largest eigenpair residual across the scans and checks was below 4 × 10⁻¹³.

For still larger sizes we sampled five sectors per grid, (1, 0), (1, 1), (1, 2), (1, 3) and (1, −1), on both finer spatial grids. This is a directional sample. The following rates describe (1, 1) on the 20 × 20 grid.

| Cells per axis | Odd | Even |
|---|---:|---:|
| 12 | −1.4993 × 10⁻⁴ | −1.3698 × 10⁻⁴ |
| 24 | −3.7837 × 10⁻⁵ | −3.4509 × 10⁻⁵ |
| 48 | −9.4796 × 10⁻⁶ | −8.6392 × 10⁻⁶ |
| 96 | −2.3709 × 10⁻⁶ | −2.1566 × 10⁻⁶ |

Doubling the size roughly quarters the decay rate along this direction. At 96 cells these time constants exceed 400,000 model units. A short simulation alone would have little power to distinguish such slow decay from neutrality. At the longest periods the absolute rates also approach the scale where grid pinning needs attention. These finite samples leave arbitrary periods, different gains, different responses and nonlinear perturbations open.

## Method and controls

For a D × D repetition, split the Fourier indices into residue classes modulo D. Multiplication by a periodic coefficient preserves each class. A class (i, j) has phase shifts 2πi/D and 2πj/D per cell. The (0, 0) sector is the previously studied single-cell system, including translations and their small grid-dependent errors. We exclude that sector from the new table. Opposite residues have identical spectra because the original operator is real.

For the centered stationary solution u, write R = sech(u). The symmetric operator −I + μ R K R is similar to the linearized field. A centered origin makes R inversion symmetric, so the Fourier matrix in each sector is real. We apply the operator with FFTs, matching the full tiled grid's Nyquist convention. A deterministic starting vector and a symmetric iterative eigensolver target the largest eigenvalue. Small residuals test the eigenpairs numerically. They cannot provide a rigorous upper bound on the entire spectrum.

Three checks guard against implementation errors.

1. For 2 × 2 and 3 × 3 repeats, compare the action in each sector against direct multiplication on the spatially tiled grid. Check the original sector against the independent single-cell eigensolver.
2. Lift the leading vector to the full spatial grid. A pure sine can lose all its amplitude when reduced to the cosine component. Select the stronger of the real and imaginary parts and verify its norm and full-grid residual. Undo the similarity transform by multiplying by cosh(u).
3. For each parity and 2, 3 and 4 repeats, evolve opposite perturbations of peak magnitude 10⁻⁵ with the original nonlinear midpoint step. Estimate growth from their separation over 64 steps of size one. The six measured rates agree with the predicted rates to within 3 × 10⁻⁹ per time unit.

## Reproduce

From the repository or the extracted atlas package, run the following with NumPy and SciPy installed.

```powershell
python -m unittest discover -s tools -p test_bressloff_sidebands.py
python tools/bressloff_sidebands.py --out "$env:TEMP/bressloff-sidebands.json"
Get-FileHash "$env:TEMP/bressloff-sidebands.json", reports/bressloff-sidebands.json
```

This generated diagnostic has no public asset mirror. Its findings are conditional on the specified implementation and are independent of any calibration to perceptual data.
