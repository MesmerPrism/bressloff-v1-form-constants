# Registration of Bressloff Figures 29–36

The [local report](../reports/bressloff-registration.json) scores 16 generated
192 × 192 images against the same targets as the Rust v3 diagnostic. It
keeps the [cortical parameter transfer](BRESSLOFF_HOLDOUT.md) distinct
from fitting on the retinal images. The [primary article](https://doi.org/10.1098/rstb.2000.0769)
supplies the cortical and retinal illustrations. No target masks or line
coordinates are included here.

## What was measured

Every row uses a common square frame. The [earlier synthesis](BRESSLOFF_REFINEMENT.md)
clipped a disk for scalar patterns and stopped enumerating contour centers
at unit radius. The targets extend into the corners. The new renderer
sums scalar waves over the whole square and enumerates lattice sites
out to twice the unit radius so that strokes can cross into the square.
It draws flat-ended segments at fivefold resolution before a Lanczos
reduction and a half-intensity threshold.

* **Fixed** uses the earlier cortical frequencies and zero phase for
  scalar waves. For each contour direction it learns a reciprocal lattice
  and quantized cell offset from cortical coordinates. The renderer tests
  the half-sum of both reciprocal vectors for a smaller cell. It requires
  integer angular order and cortical phase concentration above 0.70.
  This resolves a doubled density in one Figure 35a family. Both length
  and width scale with normalized radius r. The cortical square of side 2π
  maps to a retinal diameter of two, giving a pixel length ratio πr.
  There are no per-panel retinal fits in this arm. The earlier comparisons
  informed the choice of conventions, so this is a parameter holdout on
  familiar figures.
* **Registered** uses the retinal target for alignment and brush estimates.
  The initial center comes from the figure bounds, crop and square padding.
  Scalar panels additionally search ±0.75 pixels on each axis in 0.125
  pixel steps for the strongest joint Fourier response. Each wave's phase
  comes from its complex moment on the 15–90% annulus. A quantile threshold
  matches foreground area approximately. Contours use a single shift in
  log radius. It minimizes mean circular phase loss between observed
  and predicted offsets for all reciprocal vectors within half the
  shortest radial period. Angular origin is unchanged. The fitted
  lengths and widths per unit radius are medians over the 30–90%
  annulus. A control keeps width constant at the median unscaled width.
* **Rust v3** uses earlier fitted stills. Both this and the registered
  arm have seen the evaluation targets. Comparing them measures how
  rendering and alignment affect agreement on these particular panels.

Foreground Dice measures common active pixels. Edge Dice counts matching
horizontal and vertical neighbor transitions with no positional tolerance.
The spectral score compares log-polar Fourier magnitudes and is relatively
insensitive to phase. The [six existing criteria](../rust-v1-sim/src/models/bressloff/reports.rs)
are evaluated unchanged. A passing fitted score cannot establish
independent agreement.

## Panel scores

| Panel | Rust v3 Dice | Fixed Dice | Registered Dice | Registered edge Dice | Failed criteria after registration |
| --- | ---: | ---: | ---: | ---: | --- |
| 29a | 0.633 | 0.412 | 0.951 | 0.569 | edge |
| 29b | 0.967 | 0.476 | 0.964 | 0.768 | angle |
| 30a | 0.649 | 0.631 | 0.926 | 0.561 | edge |
| 30b | 0.707 | 0.162 | 0.955 | 0.572 | edge |
| 31a | 0.398 | 0.183 | 0.962 | 0.837 | none |
| 31b | 0.531 | 0.196 | 0.869 | 0.678 | angle, edge |
| 32a | 0.347 | 0.007 | 0.962 | 0.853 | none |
| 32b | 0.543 | 0.109 | 0.920 | 0.822 | angle |
| 33a | 0.388 | 0.439 | 0.938 | 0.835 | angle |
| 33b | 0.422 | 0.573 | 0.935 | 0.833 | none |
| 34a | 0.391 | 0.418 | 0.937 | 0.839 | angle |
| 34b | 0.382 | 0.271 | 0.319 | 0.231 | edge |
| 35a | 0.666 | 0.434 | 0.960 | 0.828 | none |
| 35b | 0.567 | 0.226 | 0.966 | 0.843 | angle |
| 36a | 0.425 | 0.106 | 0.949 | 0.839 | angle |
| 36b | 0.566 | 0.173 | 0.964 | 0.832 | none |

Across all 16 panels the mean foreground Dice is 0.536 for Rust v3,
0.301 for fixed and 0.905 for registered. Mean spectral cosine is
0.447, 0.818 and 0.942 respectively. The fixed renderer transfers
repetition more reliably than alignment. The result on 32a illustrates
that even the right spacing and direction can miss almost every pixel.

Across twelve contours, applying radial scaling to width raises mean
registered Dice from 0.721 to 0.890 with the other parameters fixed.
The registered masks meet all six criteria on five panels. Ten of
twelve registered contours clear the 0.70 edge threshold. The two
exceptions are 31b and 34b. The formal Rust stills and their original
acceptance decisions are unchanged.

## Is the score measuring the intended geometry?

**29b.** The independent Python implementation recomputes all 96
Rust comparisons to within 1.2 × 10⁻¹⁶ and the same pass/fail decisions.
The angle measurement itself has an ambiguity. The legacy statistic
uses the maximum of 24 angular sector means and compares the winning
sector centers modulo 180°. Each sector covers 15°. The pattern has
36 repeats, each 10° apart. The profile cannot resolve a 36th harmonic,
and taking an argmax can select a different equivalent repeat.

The Rust still and registered image each fail only the angle gate with
a difference of 30°, exactly three repeats. A separate diagnostic
averages the annular log-polar samples over radius, Fourier transforms
720 azimuths and divides the absolute relative phase of coefficient 36
by 36. It measures **0.022°** for the Rust still and **0.029°** for
the registered mask, modulo one repeat. This checks a known pure roll.
It cannot serve as a general replacement for the gate on multi-axis
contours. Passing the legacy angle score also need not certify local
orientation, as 34b illustrates.

**34b.** The earlier transfer test found a 44.8° mean axial discrepancy
between cortical 24b and retinal 34b. For registration only we associate
the measured locations with cortical direction classes using a 45°
offset, so that the locations can be compared despite the discrepancy.
The primary image still draws the original odd axes. With the identical
sites, stroke widths, lengths and center, rotating just the strokes by
45° raises fitted Dice from 0.319 to 0.936 and edge Dice from 0.231 to
0.840. The counterfactual fails the binned angle gate by 60°, whereas
the original passes that angle gate and fails edge overlap. The original
odd designation remains unchanged. This test isolates a geometric
difference and cannot determine the authors' intent or identify a
labeling error.

## Reproduce

From the repository root use Python 3.10+, Pillow, NumPy, SciPy and
PyMuPDF. The tests use synthetic patterns. Regeneration requires the
existing authorized local article, private v2 targets and the tracked
[holdout](../reports/bressloff-holdout.json) and [Rust stills](../reports/figure-targets/bressloff-generated-stills.json).

```powershell
python tools/test_bressloff_registration.py
python tools/bressloff_registration.py --output "$env:TEMP/bressloff-registration.json"
Get-FileHash "$env:TEMP/bressloff-registration.json", "reports/bressloff-registration.json"
```

This report stays local. Each panel's `generated_mask` is the fitted
image and `independent_mask` is the fixed-convention image. Each decodes
from base64 into 4,608 bytes, one bit per pixel in row-major order,
most significant bit first, one for foreground. The counterfactual and
constant-width controls contain scores only. The original Rust acceptance
records and calibration gates remain untouched.
