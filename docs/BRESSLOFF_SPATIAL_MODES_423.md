# Bressloff N423 spatial modes

The [two N423/M96 results](../reports/bressloff-spatial-modes-423.json)
use the corrected [stationary field](BRESSLOFF_SPATIAL_423.md) and
the two N387 vectors as starting points. The perturbation shift is
(0.009003755154396532, 0.004017676080134898). The equilibrium itself
is unshifted. We keep q = 1.0036017573926368, μ = 0.9953930048807454
and bias = 0.01 fixed.

The code checks the field and starting vector hashes, response sampling
and aperture schedule. It solves the first mode and removes it from the
second calculation using the response-slope metric. The second vector
is checked again against the original operator, with the first mode
restored. Each physical and metric residual must be below 10⁻¹¹.

## Measured N423 result

Both vectors have shape `(423, 423, 96)` and use 4002 scheduled aperture
nodes. The shifted rates and residual diagnostics are:

| mode | shifted rate | solver residuals | independent physical / metric |
| --- | ---: | --- | --- |
| first | `-3.866930582407946e-7` | eigen `3.51014e-12` | `3.51014e-12` / `3.43568e-12` |
| neighbor | `-2.121339094607322e-6` | projected `2.71320e-12`; original `2.71321e-12` | `2.71320e-12` / `2.64122e-12` |

The neighbor's D-weighted orthogonality is `2.74404e-16`. Solver-only rate
comparisons against N387, using the finer-rate magnitude denominator, are
`0.000537955` (interval `0.000519815–0.000556095`) for the first mode and
`0.000708086` (interval `0.000706269–0.000709903`) for the neighbor. Both are
classified below the 0.1% benchmark. These are targeted finite-grid
diagnostics, not full-spectrum or continuum stability claims.

Output SHA-256 values are:

```text
first-423.npy    ef5485fa1f54d3375decefd7c472ce1334392c243aeab4d1517b05251e5d35ae
neighbor-423.npy 957e41d137ea4dd7f28685087e314903d07d0a017621283088d3465387ac0412
```

The conservative peak-memory planning estimate is about 4.5 GiB, including the
N423 M96 field, Krylov work buffers, and temporaries. Twelve double real Arnoldi
columns alone are approximately 1.6 GB, and N387 peaked above 4 GB. Confirm
free memory immediately before any authorized launch. The raw float64 field
alone is 137,417,472 bytes (131.05 MiB).

## Reproduction

From the repository root run with one BLAS thread. Use a fresh copy
of the generated directories if preserving archived mode outputs.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python tools/bressloff_spatial_modes_423.py --first `
  --input Figure38-120/spatial_423/m96-423.npy `
  --warm Figure38-119/spatial_modes_387/first-387.npy `
  --out Figure38-120/spatial_modes_423/first-423.npy `
  --report Figure38-120/spatial_modes_423/first-423.json `
  --max-seconds 7200
python tools/bressloff_spatial_modes_423.py --neighbor `
  --input Figure38-120/spatial_423/m96-423.npy `
  --saved Figure38-120/spatial_modes_423/first-423.npy `
  --warm Figure38-119/spatial_modes_387/neighbor-387.npy `
  --out Figure38-120/spatial_modes_423/neighbor-423.npy `
  --report Figure38-120/spatial_modes_423/neighbor-423.json `
  --max-seconds 7200
python tools/bressloff_spatial_modes_423.py --assemble `
  Figure38-120/spatial_modes_423 `
  --report reports/bressloff-spatial-modes-423.json
python -m unittest discover -s tools -p "test_bressloff_spatial_modes_423.py"
```

The [spatial comparison](BRESSLOFF_SPATIAL_STEP.md) adds estimates
for aperture and slope integration. These two selected modes give
limited information about the rest of the spectrum.
