# Why the third wave persists at the longer period

The [longer run](../reports/bressloff-third.json) puts odd seed 11 close to a second stationary shape on the tripled 120° domain. The third wave retains 18.14% of spatial power through time 72,000. Small shape disturbances decay in the linearized calculation on two grids. The position of the pattern can still drift. On each grid the centered solution has two weakly growing directions that closely resemble translations.

## What changed after time 36,000

We replayed the 5% longer period from the same initial noise on 39 × 39 sites, with 24 orientations, a wrapped kernel, centered tanh response, unit midpoint step and gain 1.2% above the original onset. At each of the five [competition checkpoints](../reports/bressloff-competition.json) through 36,000 we checked the six leading wave indices, their power fractions and the relative equation residual. The endpoint also matched the stored first angular moments byte for byte and reproduced their scale within tolerance. That archive stores a compressed preview. We used the full 24-component replay for the calculations.

| Model time | Power in (0, 3) | Relative equation residual | Distance to stationary shape | Minimum error of any repeated cell |
|---:|---:|---:|---:|---:|
| 12,000 | 17.056% | 2.43 × 10⁻⁶ | 1.605% | 24.18% |
| 24,000 | 17.930% | 4.10 × 10⁻⁷ | 0.390% | 23.67% |
| 36,000 | 18.093% | 1.04 × 10⁻⁷ | 0.174% | 23.52% |
| 48,000 | 18.132% | 3.37 × 10⁻⁸ | 0.134% | 23.47% |
| 60,000 | 18.142% | 2.09 × 10⁻⁸ | 0.118% | 23.46% |
| 72,000 | 18.145% | 1.90 × 10⁻⁸ | 0.106% | 23.46% |

Each power fraction combines the conjugate pair and excludes spatial DC. We divide the full difference norm by the spontaneous field norm, preserving the amplitude. The last column removes the mean of the nine translated cells at each within-cell location. This orthogonal projection gives the smallest possible error for an exactly repeated cell, including the [original two-wave reference](BRESSLOFF_PERIOD.md).

## A stationary shape on the full domain

We centered the 36,000 replay using the phases of the (3, 0) and (0, 3) coefficients along their leading angular eigenvectors. Among the nine whole-cell shifts we chose the one with the smallest inversion-odd remainder. Removing that remainder changed the field by 0.133%. Starting there, Newton iteration with GMRES corrections solved for all spatial and angular components subject to joint spatial inversion. We checked the complete equation without projection. Repeating the solve on 51 × 51 sites from a Fourier interpolation of the 39 × 39 solution changed the interpolated field by 0.064%.

| Grid | (3, 3) | (3, 0) | (0, 3) | (4, 1) | (1, 4) | Maximum absolute equation residual |
|---|---:|---:|---:|---:|---:|---:|
| 39 × 39 | 54.696% | 20.697% | 18.143% | 2.774% | 2.542% | 2.43 × 10⁻¹⁵ or less |
| 51 × 51 | 54.690% | 20.699% | 18.151% | 2.772% | 2.540% | 5.08 × 10⁻¹⁴ or less |

The smaller (4, 1) and (1, 4) waves explain why a repeated cell misses so much of this field. Even a restart using only the archived preview's first angular moments recovers these five stationary power fractions within 0.0001 percentage points on the original grid.

We use the same phase rule at each checkpoint to translate the centered reference for comparison. Fractional translations are approximate on a sampled grid. At 72,000 the translated reference has a relative equation residual of 8.19 × 10⁻⁵. The small stationary residuals in the table apply at the solved positions. The report's `field` and `target` previews show the 72,000 comparison. The aligned distance uses the full fields before compression.

## Shape and position

The unrestricted spectrum uses the six largest eigenvalues of the symmetric matrix similar to the Jacobian, with the same hyperbolic secant weighting as the [two-wave calculation](BRESSLOFF_TWOMODE.md). For both grids the first two eigenvectors each have more than 99.99% of their squared norm in the span of the weighted spatial derivatives. Each of the remaining four has less than 0.01% there.

| Grid | Largest shape rate | Translation-like rates |
|---|---:|---:|
| 39 × 39 | −7.762 × 10⁻⁶ | +1.761 × 10⁻⁷, +3.538 × 10⁻⁷ |
| 51 × 51 | −7.858 × 10⁻⁶ | +1.433 × 10⁻⁹, +2.836 × 10⁻⁸ |

The leading shape rate corresponds to about 127,000–129,000 time units per factor of e in linear decay. We also shifted the initial guess by half a grid step along either axis and both together, then solved again on 39 × 39 sites. Each placement had one positive and one negative translation-like rate. All three retained a negative leading shape rate. For all five solves we integrated opposite perturbations along the leading shape direction, with maximum amplitude 10⁻⁵. Over 64 steps their separation gave rates within 7.2 × 10⁻¹² of the predictions.

The evidence supports a persistent shape near this trajectory. The positive positional rates preclude a claim of full linear stability for the sampled centered states. The calculations cover one selected start, one physical period and two spatial resolutions for the stationary solve. They leave the eventual position, selection frequency, larger domains and human perception open.

## Reproduce the comparison

Use the [Python dependencies](BRESSLOFF_REPRODUCTION.md#reproduction-instructions) from the repository root.

```powershell
python tools/bressloff_third.py --out "$env:TEMP\bressloff-third.json"
Get-FileHash "$env:TEMP\bressloff-third.json", reports/bressloff-third.json
python -m unittest discover -s tools -p test_bressloff_third.py
```
