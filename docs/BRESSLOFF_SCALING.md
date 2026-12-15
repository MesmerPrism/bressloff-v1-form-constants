# Figure 38 · When does the cubic crossing predict the full field?

**The crossing estimates approach one another as the sigmoid bias falls.**
At b = 0.01 the full contoured roll crossing occurs at about one third
of the gain excess predicted by the cubic expansion. At b = 0.000625 the
discrepancy is below 2% for both kernels. The crossing still involves
the smaller of the two transverse rates. The larger one remains positive,
so agreement in threshold does not establish a stable contoured roll.

[Figure 38 of Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769)
is schematic. We use the [shifted logistic and two kernel conventions](BRESSLOFF_EXCHANGE.md)
from the earlier roll calculation. The separate [bias study](BRESSLOFF_BIAS.md)
compares several patterns at gains set by a prescribed unequal amplitude
ratio. Here the gain is determined directly by a change in roll stability
in one transverse direction.

## Measured gain excess divided by the cubic prediction

| Bias b | Finite contoured | Wrapped contoured | Scalar control |
|---:|---:|---:|---:|
| 0.01 | 0.31825 | 0.32757 | 0.93495 |
| 0.005 | 0.55346 | 0.56609 | 0.98286 |
| 0.0025 | 0.79130 | 0.80107 | 0.99566 |
| 0.00125 | 0.93059 | 0.93477 | 0.99891 |
| 0.000625 | 0.98096 | 0.98220 | 0.99973 |

The table shows 33 spatial samples with 48 orientations or one scalar
mode. Each [report row](../reports/bressloff-scaling.json) records the
gain excess e = μ/μc − 1 and the ratio e/e_cubic. With unit-RMS angular
modes the roll radius R satisfies R² = e/a at cubic order. The transverse
rates are −d R² ± |η| R. Solving either for its nonzero crossing gives

    e_cubic = a (η/d)².

The coefficients a and d include the bias-squared terms from the shifted
response and noncritical modes. η is proportional to b = tanh(γζ/2).
For d < 0 the smaller rate crosses upward and the larger rate is positive.
For d > 0 the larger rate crosses downward and the smaller rate is negative.
The latter occurs in the scalar control. The last halving of b reduces
the discrepancy from unity by factors of about 3.64, 3.67 and 4.00 in table
order. This is consistent with a leading correction quadratic in b.
Five positive biases cannot establish its limiting order. At zero bias
the ratio is undefined.

The report uses `paired_rate` for the smaller transverse rate and
`transverse_rate` for the larger one. The inherited `cubic_rate` and
`corrected_rate` fields both estimate the larger rate. For the contoured
cases the zero tested here is in `paired_rate`. The two sides of the
crossing are recorded in `left_rate` and `right_rate`.

## Checks and limits

The [calculation](../tools/bressloff_scaling.py) uses the full stationary
roll and one 120° periodic cell. It brackets a transverse zero between
0.1 and 1.35 times the predicted excess and solves in units of that
prediction. A relative stationary refinement after the original Newton
solve reduces sensitivity to small fields. Across 30 crossings, the
stationary residual is below 1.22 × 10⁻¹⁶ and the measured Fourier
amplitude differs from √(e/a) by less than 0.096%. Close agreement of
the roll amplitude alone can therefore coexist with a large error in
the crossing threshold.

* The targeted rate is below 1.36 × 10⁻¹⁴ in magnitude. Evaluating at
  ±0.02% of the measured excess around each root gives opposite signs
  with magnitudes above 3.97 × 10⁻¹². The other transverse rate has the
  expected sign. The remaining tested sectors decay after removing
  translation.
* At 17 spatial samples and 24 orientations, or one scalar mode, a dense
  Hermitian operator in physical roll coordinates independently checks
  the two transverse rates at each root and the targeted rate on either
  side. It uses the same stationary solution and kernel as the iterative
  calculation. The maximum difference is 2.45 × 10⁻¹⁵ or less. The
  report stores both rates in descending order for the lower bracket,
  root and upper bracket.
* Repeating the calculation at 33 samples and 48 orientations changes
  the ratios by less than 5.4 × 10⁻⁸. The translation-vector residual
  reaches 6.17 × 10⁻¹⁰ on the coarse scalar grid. Translation belongs
  to the longitudinal sector, separate from the transverse crossing.
  These comparisons provide numerical checks within a fixed periodic
  cell. They supply no continuum error bound or larger-domain stability
  guarantee.

## Reproduce

Use the repository's [Python dependencies](BRESSLOFF_REPRODUCTION.md).
The work directory is optional. Include it with `--assemble` to validate
previously saved rows.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tools/bressloff_scaling.py --work replay/scaling --out replay/scaling.json
python -m unittest discover -s tools -p test_bressloff_scaling.py
```
