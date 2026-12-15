# Does the 40.9° solution match the entire spontaneous field?

Yes, within a small numerical error for these four initial conditions. By time 36,000 the finer-grid differences are **0.0012–0.0252%** of the spontaneous field norm. This includes all 24 orientations and every spatial site, before display compression. The match extends beyond the two large waves we used for alignment.

The [period study](BRESSLOFF_PERIOD.md) found an unexpected pair on the tripled 120° lattice at 95% of the original length. We used those directions to specify a candidate pattern. The new [calculation](../tools/bressloff_alignment.py) starts its stationary solve with two analytical angular eigenvectors. It uses no spontaneous field values to determine amplitudes or higher harmonics.

## Two grids, two references

The percentages measure the field difference after alignment. The last column removes the two fitted Fourier modes and their conjugates from both the difference and the normalization.

| Field and seed | 39² at 6,000 | 39² at 12,000 | 27² at 36,000 | 39² at 36,000 | Other modes, 39² at 36,000 |
|---|---:|---:|---:|---:|---:|
| Odd 11 | 1.706 | 0.0623 | 0.0626 | 0.00669 | 0.0675 |
| Odd 23 | 0.767 | 0.0279 | 0.0222 | 0.00121 | 0.0122 |
| Even 11 | 12.061 | 3.181 | 0.0517 | 0.01561 | 0.1232 |
| Even 23 | 19.669 | 5.224 | 0.0543 | 0.02513 | 0.1984 |

The odd cases reach a numerical floor earlier. The even fields still change between the last two samples. Increasing the reference resolution from 19 to 25 sites per independent wave phase changes the aligned fine-grid references by about 0.0009% for odd and 0.0033% for even. The smallest measured errors are near the reference uncertainty. Two grids cannot establish a continuum limit.

## How alignment works

1. Represent the candidate on the independent phases of reciprocal modes **(3, 3)** and **(3, 1)**. A phase harmonic (i, j) uses the physical wavevector of i times the first mode plus j times the second. This representation allows different lengths and an angle of 40.893°. Its stationary equation uses the same wrapped kernel, 24 orientations and centered tanh response as the trajectory.
2. Solve the nonlinear equation by Newton iteration with inversion symmetry to fix position. Check the maximum absolute residual of the unrestricted equation. The separate [full-domain stationary calculation](../reports/bressloff-oblique.json) tests stability against perturbations beyond the two-phase lattice.
3. Choose the most energetic of six symmetry-related wave pairs at each checkpoint. Rotate or reflect the angular samples consistently with the spatial transformation. For each of the two modes take the argument of the complex inner product between the predicted and observed angular coefficients. Those two phases determine a translation. No amplitude, angle or wavelength optimization follows.
4. Evaluate the translated Fourier series on the actual grid, summing any harmonics that coincide after sampling. Compare the full fields and separately compare all remaining spatial frequencies. The reference residual after sampling can exceed that on its native phase grid. The [report](../reports/bressloff-alignment.json) gives both.

The calculation replays eight trajectories. It verifies all eight previews and residual rates at time 12,000 against the period study and all four finer endpoints at 36,000 against the competition study. Preview agreement checks only the stored angular moments. All errors above use the uncompressed fields. These are repeated measurements of two seeds per angular field. The model was selected after observing them.

## Reproduce

Run from the repository root with the [numerical dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions).

```powershell
python tools/bressloff_alignment.py --jobs 3 --out "$env:TEMP/bressloff-alignment.json"
python -m unittest discover -s tools -p test_bressloff_alignment.py
Get-FileHash "$env:TEMP/bressloff-alignment.json", reports/bressloff-alignment.json
```
