# Which wave pair wins from noise?

Shortening the period by 5% changes the classification of every one of 12 matched starts. At the reference period, 11 reach a 60° wave pair and one remains mixed. At 95%, ten reach the 40.89° pair and two remain mixed. Nine starts switch directly between those two pairs.

The [script](../tools/bressloff_basin.py) extends the [period comparison](BRESSLOFF_PERIOD.md) on the threefold 120° field. Six random starts per parity use seeds 11, 23, 37, 53, 71 and 89 on 27 × 27 spatial points with 24 orientation samples. We hold the continuum critical wavenumber and gain fixed within each parity. Changing the period changes which spatial frequencies fit. The control grid doubles the orientation count with the same underlying initial perturbations.

## Classification at time 6,000

| Period | Odd 40.89° | Odd 60° | Odd mixed | Even 40.89° | Even 60° | Even mixed |
|---:|---:|---:|---:|---:|---:|---:|
| 95% | 5 | 0 | 1 | 5 | 0 | 1 |
| 97.5% | 2 | 4 | 0 | 0 | 6 | 0 |
| 100% | 0 | 5 | 1 | 0 | 6 | 0 |
| 102.5% | 0 | 5 | 1 | 0 | 6 | 0 |
| 105% | 0 | 5 | 1 | 0 | 5 | 1 |

Use Fourier power in all channels, combine opposite directions and discard the spatial mean. A single wave needs 90% of the total. Otherwise the top two must reach 90% together and the second must carry at least 20%. Assign their acute separation to 40.8934° or 60° within 0.5°, or record it separately. The rest are mixed. A 60° pair contains two dominant directions. A regular hexagon would require a third. The [report](../reports/bressloff-basin.json) retains the three leading waves and their power at each measurement.

* **Time.** Of 60 primary starts, 31 change class between 1,800 and 6,000, and 13 between 3,000 and 6,000. Some mixed states retain substantial third waves much longer. See the [long trajectory](BRESSLOFF_THIRD.md).
* **Threshold.** Lowering both 90% thresholds to 85% changes three final labels. Raising both to 95% changes two. The count of 40.89° pairs ranges from ten to thirteen.
* **Angular resolution.** For seeds 11 and 23 at 95%, 100% and 105%, all 12 labels match when sampling 48 orientations. At 100% the independent [relaxation report](../reports/bressloff-relaxation.json) also reproduces the leading indices and power for the two original seeds at all three times on the standard grid.
* **Boundary identification.** Replace reciprocal indices (i, j) by (i − j/3, j), keeping the area fixed. This shears the periodic cell so that opposite edges meet with a shift. Eleven of the same 12 runs yield pairs outside both angle bands, ranging from 36.59° to 53.58°. One retains 60°. The shift changes the allowed wavelengths and directions. These experiments do not establish behavior on open boundaries.

The 84 runs measure finite-time selection in specified cells. The six starts per parity are too few to estimate basin volumes precisely. They also share seeds across conditions and cannot be treated as independent participants.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
python tools/bressloff_basin.py --jobs 4 --out "$env:TEMP/bressloff-basin.json"
```
