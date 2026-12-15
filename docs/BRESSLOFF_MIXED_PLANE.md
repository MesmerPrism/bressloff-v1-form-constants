# Figure 38 · complementary mixed plane

This diagnostic extends the 1.16 single-mode rate budget to the full complex
span of the polished and neighboring M96 responses at the fixed weak shift.
The saved vectors are centered Fourier coefficients. Each is embedded at
`[-(N//2)..N//2]` modulo 3N and inverse transformed. The response slope is then
streamed one orientation at a time. The complex Gram is
`G = <V, S V>` (summed over orientations). Its diagonals reproduce the 1.16
metric norms near 0.936 and its imaginary parts are reported.

For `Z = S V`, `C = S^-1 - μD` gives `C Z = -J V`. With negative rates the
nominal response form is
`E = -(G diag(λ) + diag(λ) G)/2`. The verified metric residuals subtract the
Cauchy scalar `sqrt(lambda_max(G))*sqrt(sum_j G_jj R_j²) I`. Retained-N high
coefficients use the frequency-dependent `gamma(i,j)` and the slope floor
from the 1.16 mode-transfer report. Their column bounds are combined as
`||c||² I` by Cauchy–Schwarz. The high-frequency estimate includes the
Gaussian tail beyond a projection of 8, the quadrature allowance and the
window truncation error.

The result is conditional on the sampled finite aperture and frozen fields.
It does not bound the complementary low space, prove eigenvalue ordering, or
claim exact integration or continuum stability. The report records the
sufficient coupling condition for a future low-complement extension.
The native-aligned replay gives lower bounds `3.63373e-7` (N243) and
`3.60833e-7` (N279) on this two-dimensional complex plane. These are not whole-spectrum
claims: the complementary low space, spectral ordering, continuum integration,
and stationary-field transfer remain unresolved.

## Reproduction

From the project root, with the generated `Figure38-115` data and the
read-only `Figure38-116.zip` available:

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_mixed_plane.py --fields Figure38-115 --archive Figure38-116.zip --out Figure38-117/mixed_plane/report.json
python -m unittest tools/test_bressloff_mixed_plane.py
```

The implementation uses only NumPy/SciPy already used by the project and
unpacks the four vector inputs into a temporary directory. No source-paper
assets or absolute paths are required.
