# Nonlinear trajectories across lateral apertures

This is a numerical experiment within the [Bressloff orientation model](https://doi.org/10.1098/rstb.2000.0769). The seven half-widths and two noise realizations are choices for this experiment. They do not constitute a fit to a published figure.

## What changed by time 1,800

The initial linear preference for odd modes through 30° and even modes at 45° and 60° remained visible in the nonlinear field. At 45° the two seeds differed particularly strongly in how power was divided among the three wave pairs. The table shows base runs. Each column gives seed 11 followed by seed 37.

| Half-width | Leading parity | Even share of projected power | Largest pair's share within the three pairs | Relative field change over final 200 units |
|---|---|---|---|---|
| 0° | odd | 0.41%, 0.05% | 50.2%, 47.0% | 2.46%, 2.49% |
| 5° | odd | 0.42%, 0.05% | 50.2%, 47.2% | 2.48%, 2.49% |
| 15° | odd | 0.55%, 0.08% | 50.1%, 48.8% | 2.61%, 2.52% |
| 30° | odd | 1.45%, 0.42% | 50.3%, 55.7% | 2.95%, 3.28% |
| 45° | even | 71.95%, 82.40% | 88.2%, 52.4% | 12.50%, 6.84% |
| 60° | even | 97.80%, 97.46% | 61.0%, 52.9% | 6.74%, 3.97% |
| 90° | tied | 47.96%, 49.38% | 93.9%, 54.3% | 20.86%, 10.23% |

These are snapshots of ongoing competition. Together the three pairs carried at least 99.08% of base spatial power by time 1,800. The last 200 units changed every base field by over 2%. For comparison, halving the time step changed the final field by at most 0.00168%.

## Spatial resolution at time 1,800

All 14 comparisons from 9 to 13 sites per axis exceeded the 0.1% relative field tolerance. **All 14 direct comparisons from 13 to 17 sites met it.** The largest remaining difference was 0.0550% at 45° with seed 11. The table gives seed 11 followed by seed 37. These checks cover one instant on a single cell at fixed angular resolution. They do not establish convergence in the continuum limit or long-term stability.

| Half-width | 9 → 13 sites | 13 → 17 sites |
|---|---|---|
| 0° | 0.1621%, 0.2498% | 0.0129%, 0.0271% |
| 5° | 0.1629%, 0.2505% | 0.0129%, 0.0271% |
| 15° | 0.1747%, 0.2655% | 0.0143%, 0.0288% |
| 30° | 0.2264%, 0.3367% | 0.0205%, 0.0371% |
| 45° | 0.4920%, 0.3589% | 0.0550%, 0.0332% |
| 60° | 0.3157%, 0.2752% | 0.0316%, 0.0261% |
| 90° | 0.2694%, 0.3374% | 0.0281%, 0.0321% |

Across all 56 trajectories, initial projected growth differed from 0.01 by at most 1.66 × 10⁻⁷. The 60° symbols matched the native finite model exactly on all three grids, and the largest discrepancy between lattice and optimized gains was below 1.4 × 10⁻¹⁵.

## Matched conditions

Each row uses the larger of the even and odd peak eigenvalues from [the aperture calculation](../tools/bressloff_aperture.py) at 48 orientations. We set the reciprocal lattice angle to 120°, its generating vector length to that peak's q, and μ to 1.01 divided by that eigenvalue. This fixes linear growth at 0.01 across widths while changing physical cell size and μ. The generator checks the largest eigenvalue over **every** represented spatial frequency on all three grids.

The [trajectory generator](../tools/bressloff_aperture_runs.py) integrates the full angular field with the [native explicit midpoint step](../tools/bressloff_emergence.py). The local orientation kernel uses finite-interval normalization. The lateral term averages the directional difference of Gaussians over a symmetric interval using 96 Gauss–Legendre nodes. The two limits use a single direction at 0° and an analytic isotropic lateral average at 90°. The local orientation interaction remains active in both limits.

Each seed starts from a globally centered Gaussian draw with nominal standard deviation 0.0001 on a 9 × 9 × 48 grid. The same draw in lattice coordinates drives each width. There is no subsequent forcing or bias. The response is tanh, with no mean subtraction during integration. The base step is 1. Checks halve the step on the same grid and separately increase the grid to 13 × 13 and 17 × 17 using periodic Fourier interpolation of the initial field. All use the same end time of 1,800 model units.

## Reading the [generated data](../reports/bressloff-aperture-runs.json)

- `rms` excludes each orientation's spatial mean. `star_share` measures the fraction of this spatial power in the three fundamental wave pairs. Within these pairs, `power_split` gives orientation-summed shares in reciprocal index order (1, 0), (0, 1), (−1, −1).
- `even_fraction` uses only the top reflection-even and reflection-odd angular vectors at the selected q, rotated to each wavevector. It gives the even share of their combined projected power. At 90° the gains coincide and this split describes the chosen basis.
- `leading_norm` is the Euclidean norm of the three leading complex Fourier projections, using one representative of each conjugate pair and both parities at degeneracy. `growth` is its log ratio from time 0 to 32 divided by 32.
- `last_change` measures the full field change over the last 200 units relative to the earlier field norm. `dt_change` measures the final relative L² difference against the half-step field.
- `grid_change` compares the 9- and 13-site fields. `grid_change_13_17` compares the 13- and 17-site fields directly. Each comparison interpolates the coarser final field onto the next grid using Fourier resampling and divides the L² norm of the difference by the finer field's L² norm. No alignment or amplitude fitting is applied.

## Reproduction

Run from the repository root with NumPy and SciPy installed.

```powershell
python tools/bressloff_aperture_runs.py --out "$env:TEMP/bressloff-aperture-runs.json"
Get-FileHash "$env:TEMP/bressloff-aperture-runs.json",reports/bressloff-aperture-runs.json
python -m unittest discover -s tools -p test_bressloff_aperture_runs.py
```

The report contains finite-time diagnostics on one periodic cell. Two seeds cannot estimate basin sizes. These comparisons leave longer periods, angular convergence, exact symmetry, asymptotic selection and stability open.
