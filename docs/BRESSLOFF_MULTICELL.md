# Unequal triads develop a long-period instability

The [complete sector search](BRESSLOFF_FIRST.md) subsequently checked every
nonzero direction up to the first growing repetition on the 13 × 13 grid.
The [angular limit](BRESSLOFF_CURVATURE.md) gives the fastest directions as
the perturbation wavelength tends to infinity.

Both positive unequal patterns that resist small changes on [one cell](BRESSLOFF_RECTANGLE.md)
have a growing disturbance on a 96 × 96 repetition. The disturbance grows
very slowly. At X/Y = 0.25 its amplitude would take about 45 million decay
times to grow by a factor of e at the linear rate. At X/Y = 0.50 it would
take about 1.3 million.

The [calculation](../tools/bressloff_multicell.py) uses the finite contoured
kernel, the even orientation branch and the shifted logistic response with
bias 0.01. The two ratios correspond to excess gains of 0.00090299 and
0.00066938, respectively. All rates below are per model decay time.

## What changes as the domain grows

For each D × D repetition from D = 2 through 8, the largest growth rate
among the new disturbances is negative. The [report](../reports/bressloff-multicell.json)
keeps every sector up to complex conjugation. The longer periods use
directional samples. A single growing mode establishes linear instability
on its domain, while negative samples leave other directions open.

The complete scans used 13 × 13 sites per cell with 24 orientations. Each
ratio required 104 sector calculations across the seven sizes. We tested
the least damped sector from each size again at 17 × 17 sites. The largest
change in rate was below 5.5 × 10⁻¹³.

| Cells per axis D | Largest new rate at X/Y = 0.25 | Largest new rate at X/Y = 0.50 |
|---:|---:|---:|
| 2 | −0.00193058 | −0.00196868 |
| 3 | −0.00148337 | −0.00151138 |
| 4 | −0.00072550 | −0.00073866 |
| 5 | −0.00020690 | −0.00022379 |
| 6 | −0.00009685 | −0.00011068 |
| 7 | −0.00008297 | −0.00009946 |
| 8 | −0.00007095 | −0.00007490 |

The next table follows the same disturbance direction on both patterns. Its
phase changes by 4π/D and 2π/D when moving one cell along the two lattice
directions. This is the (2,1) Fourier residue. Each entry gives the
largest rate within that sector on the 19 × 19 grid with 48 orientations.

| Cells per axis D | X/Y = 0.25 | X/Y = 0.50 |
|---:|---:|---:|
| 48 | −6.77354 × 10⁻⁷ | −7.71122 × 10⁻⁷ |
| 96 | +2.21845 × 10⁻⁸ | +7.73415 × 10⁻⁷ |
| 129 | +6.76649 × 10⁻⁸ | +9.78136 × 10⁻⁷ |
| 192 | +5.70865 × 10⁻⁸ | +8.96683 × 10⁻⁷ |
| 384 | +1.99935 × 10⁻⁸ | +4.27566 × 10⁻⁷ |

We narrowed the sign change for (2,1) by bisecting the range from 48 to
96 at integer D. At X/Y = 0.25 the rate rises from −2.62 × 10⁻¹⁰ at
D = 90 to +4.00 × 10⁻⁹ at D = 91. At X/Y = 0.50 it rises from
−3.94 × 10⁻⁸ at D = 62 to +3.34 × 10⁻¹⁰ at D = 63. Both brackets
also hold on the 17 × 17 grid with 24 orientations. For the table and
bracket endpoints the largest change upon refinement was below
1.7 × 10⁻¹¹. Other directions could become unstable at shorter periods.

## How the calculation works

The [stationary solver](../tools/bressloff_rectangle.py) finds three
positive amplitudes X, Y, Y on a lattice whose reciprocal vectors meet
at 120°. The field z is even under joint spatial inversion. For response
f(z) = tanh(z)/(1 − b tanh(z)), the square root of the slope is
R = 1/(cosh(z) − b sinh(z)). Multiplying the perturbation by R transforms
the linearized operator to the symmetric form −I + μ R K R with kernel K.

The [Bloch calculation](BRESSLOFF_SIDEBANDS.md) groups Fourier indices by
their residues modulo D. The slope repeats on every cell and preserves
each group. Joint inversion makes the Fourier matrix real, so a symmetric
eigensolver can search each sector on a single cell. We select the stronger
of the real and imaginary parts when lifting a mode to the full domain,
since one can vanish at a self-conjugate residue. The zero residue
contains the one-cell spectrum, including two approximate translations.
Every nonzero sector is tested without removing any eigenvectors.

The spatial grids have odd lengths. On odd repetitions the two outer
Fourier columns remain distinct. Only even repetitions have a Nyquist
column requiring symmetrization. For D = 2 and 3, tests compare sector
actions with direct multiplication on the full grid. All sampled sector
eigenpair residuals were below 1.8 × 10⁻¹³. These residuals check the
computed modes without providing a rigorous bound on the full spectrum.

## Nonlinear checks

At D = 2 and 3, the leading disturbance of each pattern is transformed
back to field coordinates by dividing by R. We evolve opposite changes
of peak amplitude 10⁻⁵ on the full tiled grid for 64 midpoint steps of
size one. The logarithm of the separation ratio divided by elapsed time
estimates the linear rate. All four estimates differed from the predictions
by less than 1.3 × 10⁻⁹.

We also test the growing (2,1) disturbance at D = 129. Cells (i,j) with
the same value of 2i + j modulo D have identical fields. The nonlinear
response preserves this equality. We therefore store D distinct cells,
Fourier transform across them, and remove the phase ramp within each cell
before applying its shifted kernel. This retains all harmonics generated
by the response. A test at D = 5 compares a nonlinear midpoint step from
a random field in this subspace with the unrestricted 25-cell calculation.

On the 17 × 17 grid with 24 orientations, four midpoint steps with the
same perturbation size gave growth rates of +6.76578 × 10⁻⁸ and
+9.78141 × 10⁻⁷ at ratios 0.25 and 0.50 respectively. Both estimates
agree with the linear predictions on that grid within 1.2 × 10⁻¹¹.

The short runs measure initial growth. They leave the subsequent pattern,
selection from random starts and any relation to perceptual data open.
These results concern two operating points in the specified model.

## Reproduce

Run with NumPy and SciPy installed.

```powershell
python tools/bressloff_multicell.py --out "$env:TEMP/bressloff-multicell.json"
Get-FileHash "$env:TEMP/bressloff-multicell.json", reports/bressloff-multicell.json
python -m unittest discover -s tools -p test_bressloff_multicell.py
```
