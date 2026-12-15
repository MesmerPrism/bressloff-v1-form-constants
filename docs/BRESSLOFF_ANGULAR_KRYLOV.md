# Figure 38 · An oblique perturbation at 96 orientations

Use the [corrected hexagon-side solutions](BRESSLOFF_ANGULAR_FIELDS.md)
at 10% above onset and shift (0.009003755154396532, 0.004017676080134898)
in the native WIDER coordinates. All spatial modes and orientations of the
finite shifted system are available to the eigensolver. The search starts
with a combination of the two translations plus reproducible noise. It
targets a single eigenvalue with the largest real part, with no proof that
the computed eigenvalue is maximal.

## Two operator evaluations

The first evaluation uses a Toeplitz convolution of signed Fourier
coefficients. Inversion symmetry makes the unshifted slope coefficients
real to roundoff. We check the discarded imaginary part before using a
real representation. The aperture operator keeps both signs of the spatial
frequencies because the Bloch shift breaks their equivalence.

Write J = μWD − I, where D multiplies by the response derivative on the
3N grid and projects back to retained modes, and W applies the connectivity
symbol. The convolution routine returns μWD. Adding another identity passes
**2I + J** to ARPACK. We subtract two from the reported eigenvalue.
The test against physical-space multiplication uses the unshifted J directly.

We transform the returned vector to physical space and evaluate the Jacobian
again by lifting one orientation at a time, multiplying by the response
derivative and projecting with an FFT. The [translation trial](BRESSLOFF_ANGULAR_RATE.md)
uses this same second implementation. The physical residual divides
‖Jv − λv‖ by ‖v‖. The second residual uses the positive slope metric
⟨a,b⟩ = a*Db in both norms. The metric quotient is ⟨v,Jv⟩ / ⟨v,v⟩.

## Finite-grid comparison

| N | Aperture nodes | Rate λ | Physical residual | Slope-metric residual | Metric quotient |
|---|---:|---:|---:|---:|---:|
| 243 | 2273 | −3.884801 × 10⁻⁷ | 2.488 × 10⁻⁸ | 2.369 × 10⁻⁸ | −3.884741 × 10⁻⁷ |
| 279 | 2617 | −3.879193 × 10⁻⁷ | 2.425 × 10⁻⁸ | 2.311 × 10⁻⁸ | −3.879126 × 10⁻⁷ |

The distance between the two computed rates, relative to the finer
magnitude, is 0.14455%. Using the metric quotients gives 0.14476%.
Both exceed the 0.1% target. The slope-metric residuals are 6.10% and
5.96% of the respective rate magnitudes. They are small enough to
distinguish this mode from zero in the finite calculation, but too
large to certify a relative change near 0.1%. No spectral separation
estimate was used. A tighter solve and a bound on the next mode are
needed to separate spatial error from eigensolver error.

The magnitude of the Euclidean inner product of the two unit vectors
after zero extension is 0.999690. This supports tracking the same mode
without proving its identity or excluding an additional growing mode.
With the two saved arrays the comparison is

```python
import numpy as np
v, w = [np.load(f"Figure38-115/krylov-{n}.npy", allow_pickle=False) for n in (243,279)]
print(abs(np.vdot(v, w[18:-18, 18:-18])))
```

## Replay

The [N = 243 report](../reports/bressloff-angular-krylov.json) and
[N = 279 report](../reports/bressloff-angular-krylov-fine.json) record the
input and vector hashes. Each output vector is real in centered spatial
Fourier order, with orientation last. The 850-second iteration budget
includes setup and excludes the independent residual check. On slower
machines the budget can be increased. Results from other numerical
libraries may differ at roundoff level or have the opposite vector sign.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
foreach ($n in 243,279) {
  python tools/bressloff_angular_krylov.py --input "Figure38-115/m96-$n.npy" `
    --out "replay/krylov-$n.npy" --report "replay/angular-krylov-$n.json" `
    --max-seconds 850
}
python -m unittest discover -s tools -p 'test_bressloff_bloch_metric.py'
```
