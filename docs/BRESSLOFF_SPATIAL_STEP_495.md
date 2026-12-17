# Spatial refinement from 459 to 495 sites at 96 orientations

We compared the two [tracked modes](BRESSLOFF_SPATIAL_MODES_495.md) at
a fixed Bloch shift. The denominator for each relative change is the
magnitude of its 495-site rate. Combining the metric residuals with
the aperture and response integration allowances gave the following
intervals, rounded outwards.

| Mode | Relative change | Interval including integration | New frequencies' share of squared vector change |
| --- | ---: | ---: | ---: |
| First | 0.03630% | 0.03450% to 0.03809% | 84.06% |
| Neighbor | 0.04836% | 0.04816% to 0.04855% | 81.68% |

Both upper endpoints are below the 0.1% threshold for this step.
The allowances cover the two discrete fields at this shift. They
exclude the effect of further spatial or angular refinement and
give no bound on unmeasured modes.

## Reproduce the comparison

Extract the generated data archives into Figure38-120, Figure38-122
and Figure38-124 under the reproduction package root. The script
checks the 423-site and 459-site inputs against the earlier transfer
report. It retains the changes in both mode shapes from that step.
At 495 sites it checks the saved field, both vectors and their
provenance, then integrates each mode using 4,698 aperture nodes.
The optional `--prepare` command displays the required settings.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_spatial_step_495.py --root . --reports reports --prepare
python tools/bressloff_spatial_step_495.py --root . --reports reports --out reports/bressloff-spatial-step-495.json
```

The generated 495-site inputs are

```text
Figure38-124/spatial_495/m96-495.npy
Figure38-124/spatial_495/result.json
Figure38-124/spatial_modes_495/first-495.npy
Figure38-124/spatial_modes_495/first-495.json
Figure38-124/spatial_modes_495/neighbor-495.npy
Figure38-124/spatial_modes_495/neighbor-495.json
```

To include the earlier data in the control tests, run

```powershell
$env:BRESSLOFF_CONTROL_ROOT = (Get-Location).Path
$env:BRESSLOFF_CONTROL_REPORTS = (Resolve-Path reports).Path
python -m unittest discover -s tools -p "test_bressloff_spatial_step_495.py" -v
```
