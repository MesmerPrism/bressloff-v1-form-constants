# Tightening the two 96-orientation rate estimates

We restarted one mode per field from the [1.15 Krylov vectors](BRESSLOFF_ANGULAR_KRYLOV.md).
ARPACK targets the largest real part of 2I + J at tolerance 2 × 10⁻¹³.
The shift is subtracted before a physical-space calculation checks both
the Euclidean and slope-weighted residuals without Toeplitz multiplication.

| N | Rate | Physical residual | Slope-metric residual |
|---|---:|---:|---:|
| 243 | −3.88474117 × 10⁻⁷ | 1.97 × 10⁻¹³ | 1.91 × 10⁻¹³ |
| 279 | −3.87912575 × 10⁻⁷ | 2.95 × 10⁻¹³ | 2.87 × 10⁻¹³ |

The [combined report](../reports/bressloff-angular-polish.json) checks the
saved field, starting vector and output vector hashes. Using the finer
rate as denominator gives 0.14476% drift. The [error budget](BRESSLOFF_RATE_BUDGET.md)
includes the integration allowances. These solves target one mode per grid
and supply no count of modes closer to zero.

Run sequentially with the 1.15 inputs, or use the last command alone on
the archived 1.16 results by replacing replay/angular_polish with
Figure38-116/angular_polish.

```powershell
foreach ($n in 243,279) {
  python tools/bressloff_angular_polish.py --field Figure38-115/m96-$n.npy --warm Figure38-115/krylov-$n.npy --out replay/angular_polish/tight-$n.npy --report replay/angular_polish/polish-$n.json --max-seconds 1800
}
python tools/bressloff_angular_polish.py --assemble replay/angular_polish --report replay/polish.json
```
