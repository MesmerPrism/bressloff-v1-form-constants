# Bressloff angular refinement at N279, M120

This study refines the generated corrected N279 field `m96-279.npy` from M96 to
M120. M120 is even and divisible by three. The wavenumber, gain, bias and 3N response
grid are held fixed. The Gauss-Legendre aperture order is 2617. The source
SHA-256 is checked against `reports/bressloff-angular-polish.json` (`runs.279.field_sha256`)
before any map evaluation. The verified N243 M120 field from Figure38-118 is
spatially interpolated to N279 only for a finer-denominator comparison.

The driver streams orientations, preserves the real Nyquist split in axial
interpolation, uses the existing signed Fourier multiplier convention,
uses a half-step local preconditioner with six differences of history,
projects onto the subspace even under spatial inversion about site zero, and
accepts only finite steps that reduce RMS residual. At most 65 accepted
iterations and 75 minutes are allowed. Each accepted step writes a checkpoint
under the caller-selected visualization directory. No spectral solve is run.

Reproduce from the repository root with the generated input available at the
relative path in the command.

```text
python tools/bressloff_angular_279.py --input Figure38-115/m96-279.npy --comparison Figure38-118/angular_120/m120-243.npy --work Figure38-119/angular_279 --out Figure38-119/angular_279/m120-279.npy --report Figure38-119/angular_279/result.json
python -m unittest tools/test_bressloff_angular_279.py
```

The [report](../reports/bressloff-angular-279.json) records 17 accepted
updates. Maximum residuals are 9.30e-13 on 3N and 9.45e-13 on 5N. Relative
to the final field, the RMS correction from interpolated M96 is
0.00003488%. The RMS difference from the spatially interpolated N243 M120
field is 0.02469%. These checks concern the equilibrium on the retained band.
