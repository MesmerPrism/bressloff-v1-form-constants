# Figure 38 · Where does the stationary field change as resolution increases?

We compared the stationary fields at 423, 459 and 495 sites per axis
while keeping 96 orientations and the same model parameters. **About
77% of the squared change at each step lies in the spatial frequencies
added by the finer grid.** The rest reflects changes in frequencies
that both grids already represent.

| Sites per axis | Relative change | Added frequencies as a share of squared change |
|---|---:|---:|
| 423 to 459 | 0.007004% | 77.44% |
| 459 to 495 | 0.005765% | 77.11% |
| 423 to 495 | 0.010763% | 77.86% |

Within the frequency range shared by all three grids, the two
successive changes point in similar directions. The angle between
them is 15.83°. The second change has 53.55% of the norm of the
first. This ratio describes two measured steps. It gives no bound
on the entire omitted tail.

## How we compared the fields

We took the two-dimensional Fourier transform of each orientation
plane with forward normalization. Each grid has odd width, so its
centered frequencies form an unambiguous subset of the next grid.
Subtracting the fields after zero padding the coarser coefficients
splits the squared norm into two disjoint sums. One covers shared
frequencies and the other covers the newly added frequencies.
We sum over all orientations and divide the norm of the difference
by the norm of the finer field. The results match the stored
[459-site](BRESSLOFF_SPATIAL_459.md) and
[495-site](BRESSLOFF_SPATIAL_495.md) differences to within 10⁻¹³.

For the angle and norm ratio we projected both differences onto
the 423-site band before taking their inner product. Their sum
reproduces the projected 423-to-495 difference to within 10⁻¹⁶ in
relative norm. The [report](../reports/bressloff-spatial-field-shell.json)
describes the stationary fields only. Estimating slow decay rates
requires a separate calculation with perturbation modes.

## Reproduction

The command reads three stationary reports and their generated arrays.
The tool checks report and field digests, the sequence of starting
fields and stationary residuals at both response resolutions. It opens
one field at a time and retains one orientation plane for each
transform. Run from the repository root with the generated study
folders alongside the code.

```text
python tools/bressloff_spatial_field_shell.py --root . --reports reports --field-423 Figure38-120/spatial_423/m96-423.npy --field-459 Figure38-122/spatial_459/m96-459.npy --field-495 Figure38-124/spatial_495/m96-495.npy --out reports/bressloff-spatial-field-shell.json
```
