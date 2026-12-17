# Figure 38 · Refining the stationary field to 495 sites

We transferred the [459-site field](BRESSLOFF_SPATIAL_459.md) to
495 × 495 sites by Fourier interpolation, kept 96 orientations and
corrected the field at the same gain. The corrected and interpolated
fields differ by **0.005765%** in relative L2 norm, using the corrected
495-site field as the denominator. The largest pointwise change was
0.003182. A close match between fields alone leaves the slow decay
rates unresolved.

## Stationary checks

The [calculation](../reports/bressloff-spatial-495.json) uses 4,698
aperture nodes. We evaluated the stationary equation again on the saved
field with two different response grids. Both maximum residuals fall
below the 10⁻¹² tolerance.

| Check | Maximum defect |
|---|---:|
| Response sampled at 1,485 × 1,485 | 8.2371 × 10⁻¹³ |
| Independent response sampled at 2,475 × 2,475 | 8.2498 × 10⁻¹³ |
| Spatial inversion | 0 |

## Iteration and restarts

The method uses a half step with the preconditioner and up to six
previous differences for Type-II Anderson acceleration. If the proposed
step fails to decrease the RMS residual, the solver tries a smaller
unaccelerated step. It accepts a correction only when the RMS decreases.

The saved trajectory records one rejected attempt followed by 53
accepted updates. Rows 1, 2, 11, 12, 32 and 41 have no preceding
acceleration history. A restart reloads the field and verifies the
input and configuration hashes. It recomputes the residual and starts
a new acceleration history. A fresh run can therefore reach the same
tolerance with different intermediate states and a different file hash.

## Reproduction

Run from the repository root with the generated study folders alongside
the code. To check the exact field and its hashes, use the saved
`m96-495.npy` and `result.json` together. The following command writes
a new file and leaves the original data unchanged.

```powershell
python tools/bressloff_spatial_495.py --repo-root . --input Figure38-122/spatial_459/m96-459.npy --work Figure38-124/spatial_495 --validate-only --out scratch/verified-495.json
```

For a new solve, use a separate work directory. The low-memory option
stores the acceleration history on disk and processes it in blocks.
The solver writes `result.json` in the work directory. An optional
`--out` path receives a copy.

```powershell
python tools/bressloff_spatial_495.py --repo-root . --input Figure38-122/spatial_459/m96-459.npy --work scratch/spatial_495 --out scratch/spatial-495.json --max-calls 100 --low-memory --memory-wait-seconds 180 --pause-123 Figure38-123/PAUSE --pause-124 Figure38-124/PAUSE --pause-125 Figure38-125/PAUSE
```
