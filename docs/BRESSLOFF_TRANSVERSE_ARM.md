# Figure 38 · Which perturbation grows along the X > Y arm?

We revisited the [12 positive-product states](BRESSLOFF_POSITIVE_EVEN.md)
at excess gains from 0.071934% to 1.719946%. At every sample, the
growing shape perturbation tends to increase one of the two nearly
equal wave amplitudes while decreasing the other. The second shape
perturbation tends to preserve their equality and decays.

Both perturbations are even under spatial inversion. They differ
under the reflection that exchanges the two waves. In physical
coordinates the reflection takes site and orientation indices
`(i,j,k)` to `(i,−i−j,−k)` modulo their respective grid sizes.
We transform each eigenvector back to physical space and measure
the residuals of the **original** vector under this reflection R.
For an exchange-odd vector the residual is ‖v + Rv‖/‖v‖. For an
exchange-even vector it is ‖v − Rv‖/‖v‖.

## Where the symmetry becomes approximate

The largest exchange residuals occur at the last 31-site sample.
They reach 2.75 × 10⁻⁵ for the growing direction and 5.52 × 10⁻⁵ for
the decaying direction. Both modes exceed the 10⁻⁶ diagnostic
threshold at the final two samples. The field itself has a maximum
exchange residual of 3.99 × 10⁻⁶. These observations motivate
a finer spatial check.

A square Fourier cutoff can omit the reflected partner of a
retained wave. We measure the share of spectral energy where
`|i−j| > floor(N/2)` in centered coordinates and the norm of the
difference between reflecting before and after the Jacobian action,
divided by the vector norm. The largest values are 1.68 × 10⁻⁹ and
5.07 × 10⁻⁶ respectively.

## Numerical checks

We compute the two leading inversion-even modes at 3N and check
the Jacobian action at 5N by analytic differentiation and finite
differences. The largest residuals are 6.12 × 10⁻¹⁵ and
1.14 × 10⁻¹² respectively. Each reported X,Y,Z amplitude triple
is scaled to unit Euclidean length. Its overall sign is arbitrary.
We pad the 25-site Fourier coefficients before comparing them
with 31-site modes. Adjacent absolute cosines for matched modes
exceed 0.993. The observations concern sampled states on one
periodic cell. They leave the global branch connection open.

## Reproduction

From the repository root with Figure38-117 and Figure38-120 extracted nearby,
run the following command.

```powershell
python tools/bressloff_transverse_arm.py --input-base . --project-tools tools --positive-even-report reports/bressloff-positive-even.json --work-dir Figure38-123/transverse_arm --status Figure38-123/transverse_arm/status.txt --out reports/bressloff-transverse-arm.json --pause-marker Figure38-123/PAUSE
```
