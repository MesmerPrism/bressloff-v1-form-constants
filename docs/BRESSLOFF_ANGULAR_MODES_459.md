# Figure 38 · Two slow modes with 120 orientations

At 10% above onset on the [corrected 459-site field](BRESSLOFF_ANGULAR_459.md),
the two targeted modes decay at the same nonzero Bloch shift used for
the [96-orientation comparison](BRESSLOFF_SPATIAL_MODES_459.md).

| Mode | Signed rate | Physical residual | Metric residual |
|---|---:|---:|---:|
| first | -3.86522909e-7 | 1.49900748e-12 | 1.43369858e-12 |
| neighbor | -2.12010576e-6 | 3.88483088e-12 | 3.69425292e-12 |

The shift is (0.009003755154396532, 0.004017676080134898). We evaluated the response on
a grid of width 1377 and used 4349 aperture nodes. The stationary field
also passed an independent check at width 2295.

We interpolated the two 96-orientation starting vectors in angle,
splitting the Nyquist component. The second solve projected out the
first mode. We checked the second vector in both the projected and
original equations and required weighted orthogonality below 10⁻¹⁰.
The [report](../reports/bressloff-angular-modes-459.json) records
the vectors' hashes, residuals and provenance.

This test isolates two modes at one shift. The
[comparison across resolutions](BRESSLOFF_ANGULAR_BUDGET_459.md)
accounts separately for error in the numerical integration.

## Reproduction

Unpack the generated study data with the Figure38-122 and Figure38-123
directories alongside tools and reports. Use the first two commands
to recompute the vectors. With the saved vectors and matching JSON
files, only the last command is needed to verify and assemble them.

```powershell
python tools/bressloff_angular_modes_459.py --first --input Figure38-123/angular_459/m120-459.npy --reference-report reports/bressloff-spatial-modes-459.json --warm Figure38-122/spatial_modes_459/first-459.npy
python tools/bressloff_angular_modes_459.py --neighbor --input Figure38-123/angular_459/m120-459.npy --reference-report reports/bressloff-spatial-modes-459.json --warm Figure38-122/spatial_modes_459/neighbor-459.npy
python tools/bressloff_angular_modes_459.py --assemble --input Figure38-123/angular_459/m120-459.npy --reference-report reports/bressloff-spatial-modes-459.json --report reports/bressloff-angular-modes-459.json
```

Each solve runs on one thread with a 9000-second limit. Either
Figure38-122/PAUSE or Figure38-123/PAUSE stops the solve at the next
check. A partial iteration cannot be resumed.
