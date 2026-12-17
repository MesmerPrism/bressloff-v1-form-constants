# Figure 38 · Bounding an interpolated residual

For each of four intervals of width h, sample the residual vector at
the endpoints and quartiles. The five values determine a degree-four
polynomial. Its Bernstein basis functions are nonnegative and sum
to one, so the largest RMS norm of the five control vectors bounds
the RMS norm of the polynomial everywhere in the interval.

## Remainder

Suppose the RMS norm of the fifth derivative is at most F5 on the
path. At a fixed evaluation point take the RMS inner product of
the error with a unit vector in the direction of that error. The
scalar Lagrange remainder theorem then bounds the vector error
by F5 times the absolute nodal product divided by 120.

Rescale the interval to [−2, 2]. The nodal product becomes
(h/4)⁵ q(x), with q(x) = x(x² − 1)(x² − 4). The absolute value of
q is even. The degree-five Bernstein coefficients on [0, 1] are
(0, 0.8, 1.6, 1.9, 1.2, 0), and those on [1, 2] are
(0, −1.2, −2.9, −4.6, −4.8, 0). Thus |q| ≤ 4.8 and the RMS
remainder is at most **F5 h⁵ / 25600**.

The [centered path](BRESSLOFF_MIDPOINT_EVEN_PATH.md) uses h = 1.
The code stores the inverse collocation matrix as rational numbers,
then applies it in floating point. The estimate inherits errors
in the residuals, derivative envelope and arithmetic.

## Checks

The compact output retains the RMS values of the samples and
controls. Optional eighth-point checks compare the polynomial
with four extra evaluations in each interval. None of these
extra samples contributes to the bound.

```powershell
python -m unittest discover -s tools -p test_bressloff_midpoint_bernstein.py
```
