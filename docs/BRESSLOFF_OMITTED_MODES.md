# Figure 38 · Restoring spatial frequencies on a frozen field

The weakly decaying mode at each 1.16 resolution gives a **negative
response-form trial** when all spatial frequencies are restored while
the field itself is held fixed. This is a conditional calculation for
the 96-channel local matrix and continuous spatial and aperture integration.
It identifies a failure of stability transfer by simple zero padding.
A field stationary in the truncated equations can have a nonzero residual
in the larger space. The calculation does not determine the stability of
a corrected equilibrium in that larger space.

| N | Retained energy upper bound | Omitted connectivity lower bound | Restored energy upper bound |
|---|---:|---:|---:|
| 243 | 3.886 × 10⁻⁷ | 1.681 × 10⁻⁶ | −1.285 × 10⁻⁶ |
| 279 | 3.880 × 10⁻⁷ | 1.232 × 10⁻⁶ | −8.390 × 10⁻⁷ |

## Same input direction, different response spaces

Fix the trigonometric interpolant u of a stored field. Let S be spatial
multiplication by the response derivative at u, D the Hermitian connectivity
at the weak oblique shift, P the retained spatial square, and H = I − P.
Let v be the unit, centered Fourier vector from the [tight solve](BRESSLOFF_ANGULAR_POLISH.md),
extended by zeros. Put z = S v and S_N = P S P on the retained space.

Since v = Pv, the inverse-slope contribution to the energy of z is
⟨v,Sv⟩ in both calculations. In the retained form this uses
S_N⁻¹ Pz = v. Connectivity preserves each spatial frequency. Therefore

    ⟨z,(S⁻¹ − μD)z⟩ = ⟨Pz,(S_N⁻¹ − μD)Pz⟩ − μ ⟨Hz,D Hz⟩.

The [rate budget](BRESSLOFF_RATE_BUDGET.md) bounds the retained term from
above by (|λ| + R) s ‖v‖², where R includes the eigensolver residual and
the integration allowance and s = 1/(1−0.01²). This bound uses only the
finite compression at fixed u.

For the omitted term, let T be the projection onto the sine and cosine
of twice the axial angle. The code checks the minimum eigenvalue of the
actual 96-channel local matrix minus 1.633 T. Because the lateral diagonal
is nonnegative at every frequency, D ≥ 1.633 T − 0.634 I. This gives
a lower bound from just two norms, ‖THz‖ and ‖Hz‖.

## Controlling aliasing in the two norms

All Fourier norms sum over channels and use spatial mean-square
normalization. A p = 7N grid gives sampled norms b and a respectively.
Use the [strip estimates](BRESSLOFF_MODE_TRANSFER.md) with common
half-width h equal to the minimum certified width, slope magnitude bound
L = s / cos²(B), and B the maximum imaginary bound over channels.
Let d = (N−1)/2. Tile the infinite lattice by p-wide centered squares.

For a tile displaced by (jp,kp), shift the integration contour by h in
each coordinate with nonzero tile index and choose its sign to damp the
coefficients. The square-summed norm of the shifted v grows by at most
exp(hd) per shifted axis. Multiplication by the shifted slope costs
at most L. Parseval then bounds the tile norm by L ‖v‖ times a product
of factors, one per nonzero tile coordinate j,

    exp(−h ((|j|−1)p + (p+1)/2 − d)).

Summing the off-center tiles gives ε = L ‖v‖ (2t + t²) for
t = 2 exp(−h ((p+1)/2 − d)) / (1 − exp(−hp)).
This bounds both the omitted norm outside the center tile and the
folded error inside it. Orthogonal projection cannot increase the error.
Thus ‖THz‖ ≥ max(0,b−ε) and ‖Hz‖ ≤ a+2ε. The
[report](../reports/bressloff-omitted-modes.json) gives ε below 2 × 10⁻⁵
on each grid. These are floating-point evaluations without directed
rounding.

The negative trial does not contradict a positive high-block bound.
It involves both low and high components. The finite Schur tests in 1.16
permit high completions only within the retained square. Extending the
square changes which components of the response are available.

## Replay

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python tools/bressloff_omitted_modes.py --fields Figure38-115 --vectors Figure38-116/angular_polish --out replay/omitted-modes.json
python -m unittest discover -s tools -p test_bressloff_omitted_modes.py
```
