# Two checks on the Bressloff roll comparisons

The 34b measurements below use the journal illustration. The [comparison
across editions](BRESSLOFF_RETINAL.md) finds an odd 34b in the author
manuscript. The [full nonlinear roll calculation](BRESSLOFF_EXCHANGE.md)
extends the cubic check below.

The [calculation](../tools/bressloff_audit.py) and [report](../reports/bressloff-audit.json)
test alternative explanations for two discrepancies in
[Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769).
The [author manuscript](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
also labels 34b odd and predicts an exchange in §6.3. The
[Nonlinearity companion, Fig. 2](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/no1405.pdf)
distinguishes cortical roll parities at a different rhombus angle. It supplies
no alternative retinal 34b. A targeted search for errata and corrections on
2026-12-12 found no verified correction. The published labels and existing
acceptance decisions stand.

## Can the other spiral direction explain 34b?

The [earlier comparison](BRESSLOFF_REGISTRATION.md) measures a 45° discrepancy.
At a normal angle of 22.5°, reflecting the normal also moves it by 45°.
We can distinguish the two explanations because a roll alternates perpendicular
strokes on successive half periods. Its spatial phase and stroke direction must
agree together.

Use the [cortical center frequency](BRESSLOFF_HOLDOUT.md) divided by two for
the roll wave vector k, with normal angle α. Use cortical coordinates x, or
(log radius, azimuth) on the retina. For stroke angle φ subtract azimuth on
the retina. Form the two complex means

    M± = mean exp(i [2(φ − α) ± k·x]).
    S  = Re(M+ M−).

Translation adds opposite phases that cancel. Reversing k interchanges the
means. On an ideal alternating lattice S is +1 for axes along or perpendicular
to the normal and −1 for axes at 45°. Rotating both positions and strokes
together preserves S, as does a consistent reflection. A small magnitude
indicates weak joint support, so the sign alone would be uninformative.

| Published roll | Cortical S | Retinal S |
|---|---:|---:|
| 21b → 31b even | +0.99994 | +0.99938 |
| 22b → 32b odd | −0.99988 | −0.99938 |
| 23b → 33b even | +0.99961 | +0.99893 |
| 24b → 34b odd | −0.99989 | +0.99896 |

For 34b, the alternative reflected k has magnitude 0.00058. Omitting angular
transport gives 0.00019. The original k gives S above +0.998 separately in
the 15–40%, 40–65% and 65–90% radial bands. This favors even roll geometry
at the transferred normal. Simply exchanging the two retinal labels would
still leave one mismatch. The same source strokes inform both this diagnostic
and the earlier comparison. They cannot establish how the illustration arose.

## Does a direct field projection give a positive cubic gap?

Use the [finite kernel assumptions](BRESSLOFF_SELECTION.md) at fixed q = 1
near the even maximum. Collocate the local Gaussian difference at N uniformly
spaced axial angles with shortest angular distance and weight 1/N. The lateral
diagonal is the mean of (exp(−x) − exp(−9x))/2 for x = (q cos(φ−s))²/2,
with 48-point Gauss–Legendre integration over s in [−π/3, π/3]. Normalize
the top eigenvector u to unit cosine fundamental. This route bypasses the
Fourier matrix and Bessel expansion.

On a 12 × 12 grid of independent spatial phases p and t set A = u(φ) cos p,
B = u(φ−120°) cos t. With F(z) = z − tanh z, h = R/4 and brackets averaging
all three coordinates, estimate

    a = ⟨A F(2RA)⟩ / R³
    b = ⟨B [F(2RA + 2hB) − F(2hB)]⟩ / (R² h)
    d = b − a.

The cubic term of F is z³/3. Averaging the spatial cosines gives a → γ₀
and b → 2γ₁₂₀° in the normalization of manuscript Eq. 6.9. Extrapolate
R = 0.004 and 0.002 linearly in R². Both raw estimates also have negative
gaps in all six contoured runs.

| β/W₁ | d at N = 48 | N = 96 | N = 192 |
|---|---:|---:|---:|
| 0.01 | −0.00011243 | −0.00011245 | −0.00011245 |
| 0.40 | −0.00722790 | −0.00722610 | −0.00722565 |

**Threshold convention.** In [manuscript Eqs. 6.14–6.17](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf)
a roll has R² = Λ/a. Its largest transverse rate is −dR² + |η|R.
For d < 0 there is no exchange at positive amplitude. For d > 0 and
nonzero η the crossing is at Λ = **a**(η/d)². The right endpoint printed
in Eq. 6.17 equals the squared crossing amplitude and agrees with the
growth threshold when a = 1.

As an algebraic control set η = 0.01 independently of the centered tanh,
whose quadratic coefficient vanishes. For u = 1 the crossing is 0.0001.
For constant u = 0.8 the projected a and d are both 0.4096. Diagonalizing
the two transverse modes gives positive then negative rates at ±1% around
Λ = 0.00024414. At the printed endpoint 0.00059605 the rate is already
−0.00021458. These controls test the amplitude equations with prescribed
coefficients. The projection isolates the direct cubic term and cannot
exclude a secondary transition in the full nonlinear field.

## Reproduction

Use Python 3.10+, NumPy, SciPy, PyMuPDF and the same authorized article and
holdout report as the [transfer test](BRESSLOFF_HOLDOUT.md). The unit tests
use synthetic inputs only. The local report contains aggregate metrics.

```powershell
python tools/test_bressloff_audit.py
python tools/bressloff_audit.py --out "$env:TEMP/bressloff-audit.json"
Get-FileHash "$env:TEMP/bressloff-audit.json", reports/bressloff-audit.json
```
