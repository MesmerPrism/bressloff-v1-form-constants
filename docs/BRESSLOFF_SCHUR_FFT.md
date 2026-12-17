# Figure 38 · Checking the Fourier product for the Schur reduction

We tested a faster way to apply the response derivative at zero
Bloch shift. On a grid of width N, the difference between any two
retained Fourier indices lies between −(N−1) and N−1. Embedding the
corresponding coefficients of the derivative in a grid of width 2N
therefore gives the retained convolution without aliasing. We still
sample the nonlinear response on a grid of width 5N.

## Numerical checks

On the 27-site field, the Fourier method and the
[earlier dense calculation](BRESSLOFF_SCHUR_27.md) agreed to within
4 × 10⁻¹⁵ in relative norm for three test vectors and four Schur
columns. On the 33-site field, we also multiplied directly on the
5N grid. The relative difference in the action of the symmetric
form H was below 10⁻¹³ for each of the four reconstructed columns.

We used the first angular harmonic pair at each spatial frequency.
The complementary solves had relative residuals below 10⁻¹¹.
Inverting the spatial frequencies paired columns 2 and 64, and
columns 3 and 65, with the same sign. Both partners were computed
independently. The [report](../reports/bressloff-schur-fft.json)
records the individual comparisons. Four columns alone cannot
bound the spectrum of the full matrix.

## Reproduction

Run from the package root with the generated Figure38-121 data
directory alongside tools and reports.

```powershell
python tools/bressloff_schur_fft.py --source27 Figure38-121/gap_scan/corrected-n27-5n.npy --source33 Figure38-121/gap_scan/corrected-n33-5n.npy --work Figure38-124/schur_fft --out reports/bressloff-schur-fft.json --columns 4
```
