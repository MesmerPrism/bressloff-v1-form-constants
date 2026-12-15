# Bressloff angular defect

This diagnostic asks a separate question from spatial/continuum refinement:
how much does the actual WIDER stationary field change when its 48 preferred
orientations are independently represented at 96 axial nodes? It freezes the
archived physical `q` and gain; it does not solve a new stationary equation and
it does not compute a stability rate.

`tools/bressloff_angular_defect.py` hash-checks
`Figure38-wider-fields.zip`, interpolates the periodic axial field with an
explicit real-Nyquist split, evaluates the nonlinear response on `3N`, and
reassembles the local operator and WIDER aperture symbol at each refined
orientation. Lifted orientations are streamed and only the retained spatial
Fourier band is kept. The WIDER tail-pruning rule omits only the existing
Gaussian tail outside `|projection| < 10`.

Replay from the project root (single-threaded):

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_angular_defect.py --fields <Figure38-wider-fields.zip> --n 243 279 --out reports/bressloff-angular-defect.json
```

The archived inputs are the native 48-orientation fields at `N=243` and
`N=279`, with WIDER aperture orders 2273 and 2617. Their recorded stationary
residuals are `5.5685e-15` and `4.7767e-14`, respectively. These are baseline
evidence only; stationarity is not a stability claim.

The completed N=243 comparison gives an independently evaluated 48-node
baseline RMS of `2.8723378104815884e-16` (maximum `5.581472783955377e-15`).
At 96 orientations the full fixed-field residual RMS is
`1.0956667971997574e-6` (maximum `1.0752138821068513e-5`). The coarse
interlaced check is `2.9977231294053233e-12` RMS, the new odd/interlaced
orientations are `1.5495068444388886e-6` RMS, and the orientation-tail RMS is
`1.0720143360003343e-7`.

At N=279 the corresponding baseline RMS is `4.0111e-16` (maximum
`4.7878e-14`), while the full 96-orientation residual RMS is `1.09595e-6`
(maximum `1.08187e-5`). The coarse interlaced check is `2.9981e-12` RMS, the
new odd/interlaced orientations are `1.54990e-6` RMS, and the orientation-tail
RMS is `1.07231e-7`. Values above are residual diagnostics, not stability
rates. Both grids show the 48 field is not stationary at 96 orientations, but
these two fixed-field checks do not establish an angular or continuum limit.

The exact next discriminating step is an independently corrected 96-orientation
field at both N values, followed by a bounded comparison of the corrected
fields; no higher angular resolution is required by this report.

Focused checks:

```powershell
python -m unittest discover -s tools -p 'test_bressloff_angular_defect.py'
```
