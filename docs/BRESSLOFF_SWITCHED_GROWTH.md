# Figure 38 · Growth on the switched branch at 10%

The [10% endpoint](BRESSLOFF_SWITCHED_ARC.md) has a growing disturbance
on the retained N = 45 grid. The [report](../reports/bressloff-switched-growth.json)
evaluates the full physical linearization without an inversion constraint.
The stationary residuals were 5.12 × 10⁻¹⁴ at 3N and 5.23 × 10⁻¹¹ at 5N.

| Response sampling | Largest trial quotient | Full residual in response norm |
|---|---:|---:|
| 3N | 0.007916951316 | 2.61 × 10⁻⁵ |
| 5N | 0.007916951318 | 2.61 × 10⁻⁵ |

Let M be multiplication by the sampled response slope between Fourier
interpolation and projection. It is positive on the retained field space.
The Jacobian J = μDM − I need not be symmetric in the Euclidean metric.
The product MJ is symmetric because the kernel D is symmetric. Consequently
the response-weighted Rayleigh quotient of any real trial bounds the largest
eigenvalue from below. A positive quotient is sufficient to detect growth.
Its value need not coincide with any eigenvalue.

The six real and imaginary wave quadratures start the trial space. We remove
both spectral translations and orthonormalize in the M inner product.
At each step we add the residual of the largest Ritz pair after removing
components in the existing space. The reported subspace dimension is 36.
The two tests agree on the sign. Identifying this disturbance with the one
[near onset](BRESSLOFF_SWITCH_STABILITY.md) requires tracking the intervening
eigenspaces. The result concerns one periodic cell and a finite spatial grid.

## Replay

```powershell
$env:PYTHONPATH='tools'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_switched_growth.py --field Figure38-115/switched-45-10.npy --out replay/switched-growth.json
python -m unittest test_bressloff_switched_growth test_bressloff_response_ritz
```
