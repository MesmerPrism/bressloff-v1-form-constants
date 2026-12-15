# Why Figure 34b differs between versions

The [author manuscript hosted by Martin Golubitsky](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
shows an **odd** rhombic roll in Figure 34b. Its stroke orientations agree
with the prediction from Figure 24b to within 0.144° on average.
In the [journal article](https://doi.org/10.1098/rstb.2000.0769), the
same comparison gives 44.805°. Both captions specify odd parity. The journal
illustration has the even geometry seen in Figure 33b.

This resolves which parity the manuscript illustrates. It also explains why
the [journal transfer test](BRESSLOFF_HOLDOUT.md) found an exception. The two
versions cannot establish how the difference arose. Keep the odd model
prediction and the journal discrepancy together. The original journal scores
and acceptance rules remain unchanged. These comparisons do not establish
calibration or an official correction.

## What changed at the same locations?

The [calculation](../tools/bressloff_retinal.py) matches centers in log radius
and azimuth by minimum total distance, allowing azimuth to wrap. It uses
each center at most once and ignores angles during assignment. All centers
in the smaller set must match within the existing 0.02 tolerance. Differences
of individual stroke angles are measured modulo 180°. The [report](../reports/bressloff-retinal.json)
contains only aggregate measurements, source links and SHA-256 identifiers.

| Manuscript and journal | Matched centers | Extra journal centers | Maximum distance | Mean angle difference |
|---|---:|---:|---:|---:|
| 31b | 777 | 0 | 0.00062 | 0.004° |
| 32b | 777 | 0 | 0.00064 | 0.009° |
| 33b | 894 | 1 | 0.00062 | 0.011° |
| 34b | 894 | 1 | 0.00228 | **44.995°** |

Within the manuscript, 33b and 34b differ by 44.995° at 894 matched centers.
Within the journal, they differ by 0.012° at 895 centers. This comparison
supports a change of orientation at nearly identical positions. It does
not demonstrate literal duplication of the artwork.

## Do the vectors and visible pixels agree?

Use the [previously fixed cortical frequencies](BRESSLOFF_HOLDOUT.md)
for both versions. Estimate each cortical axis family from its own version.
In 24b, both versions give −22.502° modulo 90°. In the retinal figures,
subtract the polar angle and compare with the nearer of the two perpendicular
cortical axes. Sample the 15–90% annulus, excluding strokes shorter than
or equal to 0.3 points. The manuscript uses the measured square width and
the journal retains the holdout width of 140.8 points. As a sensitivity
check, using the measured square width in the journal too puts one center
in each rhombic roll just below the 15% inner boundary. That leaves 894
strokes per panel and both journal signed powers remain above +0.9989.

The [signed power S](BRESSLOFF_AUDIT.md) combines the alternating stroke
directions with spatial phase. As a separate check, render each page region
in grayscale at eight pixels per point. For every pixel in the annulus, use
the intensity gradient direction ψ, azimuth θ and cortical normal α.
Average cos(4(ψ − θ − α)) weighted by squared gradient magnitude. A 90° turn
from an edge tangent to its gradient leaves the vote unchanged. This check
uses the visible image without consulting stroke centers or line commands.
Positive values favor even axes and negative values favor odd axes.

| Roll | Manuscript S | Journal S | Manuscript pixel vote | Journal pixel vote |
|---|---:|---:|---:|---:|
| 31b | +0.99941 | +0.99938 | +0.763 | +0.766 |
| 32b | −0.99937 | −0.99938 | −0.784 | −0.783 |
| 33b | +0.99892 | +0.99893 | +0.775 | +0.774 |
| 34b | **−0.99896** | **+0.99896** | **−0.784** | **+0.774** |

The manuscript has separate embedded graphics titles for 33b and 34b.
The rendered image confirms the sign change independently of how those
graphics encode their strokes. All three controls retain their signs.

## Reproduce the comparison

The tests use synthetic inputs and the included aggregate report. Recomputing
requires authorized copies of the linked manuscript and journal PDF, Python
3.10+, NumPy, SciPy and PyMuPDF. The reference render used PyMuPDF 1.27.1.
The SHA-256 fields identify the two specific inputs. A repackaged PDF may
require different layout handling, and rasterization can vary by version.
Run from the repository root, supplying the PDF locations with the two
optional arguments when using a different local cache.

```powershell
python tools/test_bressloff_retinal.py
python tools/bressloff_retinal.py --out "$env:TEMP/bressloff-retinal.json"
Get-FileHash "$env:TEMP/bressloff-retinal.json", reports/bressloff-retinal.json
python tools/bressloff_retinal.py --help
```
