# A periodic input control for the spectral field

A uniform oscillation can suppress the growth of a spatial mode in this
model. Changing the period changes how strongly the uniform field follows
the input. **When the uniform response amplitude is held fixed, the
predicted growth rate is identical across periods.**

This [calculation](../tools/bressloff_periodic.py) adds a prescribed
external input to the spectral field. [Bressloff et al. (2001)](https://doi.org/10.1098/rstb.2000.0769)
include an input term in the general field equation, also seen in the
[author manuscript, Eq. 2.1](https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf).
The periodic choice and its parameters are our theoretical extension.
The [unforced benchmark](BRESSLOFF_REPRODUCTION.md) and the separate
[coupled laboratory](COUPLED_LAB.md) retain their original equations.

## Uniform orbit and spatial growth

Use the benchmark's centered tanh response, wrapped local orientation
kernel and equal lateral Gaussian strengths. Let K denote the same
spectral operator. We add the same input to every position and orientation,
so no spatial wave or preferred direction enters the forcing. With time
in decay units the system is

    du/dt = −u + μ K tanh(u) + A cos(ωt),    ω = 2π/T.

The constant mode of K is zero. The local Gaussian contributions cancel
at angular mode zero and the lateral contributions cancel at zero spatial
frequency. Hence a uniform field has the exact periodic solution

    u₀(t) = A [cos(ωt) + ω sin(ωt)] / (1 + ω²)
    B = A / √(1 + ω²),

where B is the peak absolute response. About this orbit a perturbation
of a K eigenmode with eigenvalue κ obeys the scalar equation

    dv/dt = [−1 + μ κ sech²(u₀(t))] v.

All modes share the same time-dependent factor, preserving their order
by growth rate for positive μ. At critical gain μc the largest κ is 1/μc.
For relative excess e = μ/μc − 1 the largest Floquet exponent is

    λ = −1 + (1 + e) mean over θ of sech²(B cos θ).

Integrating over a quarter cycle suffices by symmetry. For positive gain,
λ cannot exceed the unforced rate e. At fixed A > 0 the peak response B
increases with T, and the averaged slope decreases. This model therefore
has no intermediate maximum of growth versus period. The argument relies
on the uniform input, centered response and the zero constant mode. It
does not extend directly to a finite-interval local kernel with nonzero
mean, a shifted sigmoid, or interacting excitatory and inhibitory fields.

## Two comparisons

The [report](../reports/bressloff-periodic.json) uses the even and odd
benchmarks separately. Each has 9 × 9 spatial sites, 24 axial samples
and a periodic cell with 120° reciprocal basis. Their critical gains
differ, but the predicted rates coincide at fixed excess.

| Period T | A = 0.25, e = −0.012 | A = 0.25, e = +0.012 | B = 0.15, e = +0.012 |
|---:|---:|---:|---:|
| 4 | −0.020825 | +0.002961 | +0.000742 |
| 8 | −0.030733 | −0.007188 | +0.000742 |
| 16 | −0.038044 | −0.014676 | +0.000742 |

With A = 0.25 and e = +0.012 the exponent vanishes at T ≈ 4.96087.
For the last column we choose A separately at each T to keep B fixed.
The rates describe infinitesimal spatial disturbances around a uniform
periodic solution. They give no evidence about nonlinear pattern selection,
perception or physical timing.

## Numerical checks

For zero input the extension evaluates both midpoint stages independently
of the original step function. We pair each update with the original
solver from identical Gaussian initial fields at seeds 11, 23, 37 and 53
for both 120° primary runs. The comparison spans all 1,800 updates at
unit step, seven stored spatial RMS checkpoints and the final critical
wave amplitudes. We also check the largest kernel eigenvalue across every
spatial frequency on each grid. All eight trajectories matched exactly
at every update. The checkpoint and final amplitude discrepancies were
zero. The largest error in μc κ relative to unity was below 7 × 10⁻¹⁶.

For the driven comparisons we initialize at u₀(0) plus and minus a
perturbation of size 10⁻⁵ along the first critical wave. Its angular
profile has unit RMS. Both fields evolve under the full nonlinear
equation for 16 time units, spanning whole periods. The log ratio of
the final to initial separation projected on that wave, divided by 16,
estimates λ. The midpoint step sizes are 1/8, 1/16 and 1/32. The
report stores aggregate diagnostics only.

All 54 measured rate signs agree with the cycle integral. The maximum
absolute rate errors are 1.081 × 10⁻⁴, 2.577 × 10⁻⁵ and 6.292 × 10⁻⁶
at the three successive resolutions. Each halving reduces the error by
a factor between 4.08 and 4.23, consistent with second-order time stepping.
The small spread among numerical rates in the fixed-B control shrinks
under refinement.

## Reproduce

Use Python, NumPy and SciPy. The optional `--reference` argument accepts
a regenerated copy of the unforced emergence report.

```powershell
python tools/test_bressloff_periodic.py
python tools/bressloff_periodic.py --out "$env:TEMP/bressloff-periodic.json"
Get-FileHash "$env:TEMP/bressloff-periodic.json", reports/bressloff-periodic.json
```
