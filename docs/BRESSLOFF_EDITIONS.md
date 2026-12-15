# Figure 34b with the drawing parameters held fixed

The [orientation measurements](BRESSLOFF_RETINAL.md) indicate odd geometry in the [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf#page=55) and even geometry in the [journal version](https://doi.org/10.1098/rstb.2000.0769). We also checked whether our previously generated images transfer between editions. They transfer only partially.

## Reusing the earlier images

The [comparison](../reports/bressloff-editions.json) takes both generated masks from the original [registration report](BRESSLOFF_REGISTRATION.md). We rendered each publication at two resolutions, using its square figure bounds. We reduced the continuous ink coverage to 192 × 192 and computed its normalized dot product with each binary mask. A value of 1 means perfect proportional agreement. This score depends on the placement and width of the marks. It is separate from the existing binary Dice score.

| Target | Earlier 33b fit | Earlier 34b fit |
|---|---:|---:|
| Journal 33b | 0.903 | 0.349 |
| Journal 34b | 0.903 | 0.349 |
| Manuscript 33b | 0.793 | 0.278 |
| Manuscript 34b | 0.281 | 0.334 |

These values use the higher render resolution. The lower resolution changes every entry by less than 0.002. Both previous fits used the journal edition. The weak overlap with manuscript 34b is instructive. The predicted odd roll alternates between two perpendicular sets of strokes. Knowing the axes leaves a choice of which strokes go at which locations.

For a separate diagnostic, rotate the earlier 34b strokes at their existing centers with all other drawing parameters held fixed. The journal 34b score peaks at 0.934 for a 45° rotation among the four tested choices. The manuscript 34b score peaks at 0.671 for 90°, exchanging the two perpendicular orientations. These post hoc controls cannot be used to increase the original acceptance count.

## Fitting each illustration

We then kept the cortical lattice and directions fixed and measured the manuscript's own radial origin, stroke length and width. We used the previous registration method and the exact square center, without an extra stroke rotation. At unit radius, manuscript 34b uses length 20.78 and width 1.09 pixels. The corresponding journal fit uses 13.85 and 2.73 pixels. The difference in the two fitted log-radius shifts is about 0.144.

| Manuscript target | Dice at 4× | Dice at 8× | Checks passed at both resolutions |
|---|---:|---:|---:|
| 33b | 0.877 | 0.882 | 5/6 |
| 34b | 0.866 | 0.865 | 6/6 |

For these checks only, pixels with more than half ink coverage are active. The 33b fit misses the lattice angle test. The 34b result measures agreement after fitting to that illustration. The [frozen journal scores](BRESSLOFF_REGISTRATION.md) stand. The atlas shows separate 768-pixel grayscale model renderings to preserve thin lines. Its checks use the original 192-pixel masks. No source pixels or extracted coordinates are included.

## Reproduction

The generator needs both editions as described in [the source comparison](BRESSLOFF_RETINAL.md), the existing reports and PyMuPDF. The tests use generated inputs.

```powershell
python tools/bressloff_editions.py --out "$env:TEMP/bressloff-editions.json"
Get-FileHash "$env:TEMP/bressloff-editions.json", reports/bressloff-editions.json
python -m unittest discover -s tools -p test_bressloff_editions.py
```
