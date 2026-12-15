# Bressloff angular refinement at M120

This study refines the generated fixed N=243 field `m96-243.npy` from M96 to
M120. M120 is even and divisible by three. The wavenumber, gain, bias and 3N response
grid are held fixed. The Gauss-Legendre aperture order is 2273. The source
SHA-256 is checked against the angular-polish input before any map evaluation.

The driver streams orientations, preserves the real Nyquist split in axial
interpolation, uses the existing signed Fourier multiplier convention, and
uses a half-step local preconditioner with six differences of history,
projects onto the subspace even under spatial inversion about site zero, and
accepts only finite steps that reduce RMS residual. At most 100 accepted
iterations and 80 minutes are allowed. Each accepted step writes a checkpoint
under the caller-selected visualization directory. No spectral solve is run.

Reproduce from the repository root with the generated input available at the
relative path in the command.

```text
python tools/bressloff_angular_120.py --input Figure38-115/m96-243.npy --work Figure38-118/angular_120 --out Figure38-118/angular_120/m120-243.npy --report Figure38-118/angular_120/result.json
python -m unittest tools/test_bressloff_angular_120.py
```

The [report](../reports/bressloff-angular-120.json) records 17 accepted steps.
The maximum stationary residual fell from 1.45e-6 to 9.12e-13 on 3N.
On reevaluating the saved field at 5N it was 9.19e-13. The relative RMS
correction was 3.48e-7 using the M120 field as denominator. These are field
checks at fixed bandwidth. See [the mode comparison](BRESSLOFF_ANGULAR_MODES_120.md)
for the much smaller rates of change of perturbations.
