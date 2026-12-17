# Figure 38-125 constrained first-wave diagnostic

This diagnostic uses the generated repository backend directly through
`bressloff_oversample`; it contains no custom kernel or synthetic production
response. The finite setup is `Hexagon("even", 45, 48)`, with 5N response
through `Padded(h, 225, .06)` and the independent 7N check through
`independent_rhs(Padded(h, 315, .06), field)`.

Inputs are read from the bundle root:

- `Figure38-connection/forward-45-8.npy` — SHA-256
  `af71a8148a555bd56afdac284a2f36f3aa0d949ea7c5a30f9fa699d7629ceb17`
- `Figure38-125/constrained_path/small-x-step-04.npy` — SHA-256
  `d3e31cbf20a81f36bbf7f42f6e033179fdbce7ab97beb8a08293e69d6bf70135`

The run data root stores only the canonical field and run reports:
`run1/Figure38-125/constrained_wave/absent-45.npy`. Its SHA-256 is
`b985a071bf1fe73cb1fb078927d976ca17ddc734cd904bdf3c1fc4d726219df0`.

`P` first applies `ov.b.even`, which in this backend inverts spatial axes only.
It then FFTs axes `(0,1)` and zeros only `z[1,0,:]` and `z[-1,0,:]`, before
inverse FFT and real extraction. All other spatial frequencies and angular
sine content remain available. The projected Jacobian and preconditioner are
`P J P + (I-P)` and `P M P + (I-P)`, with the backend preconditioner called by
`.matvec(p_value.ravel())`.

Forcing validation is unprojected. If `F5 = Padded(h,225,.06).rhs(field)`,
the expected full 48-angle forcing is
`G = 2*cos(x)*Re(fft2(F5, norm="forward")[1,0,:])`; the 5N and independent 7N
residuals must each match `G` to `1e-12`. Angular power uses the spatial
coefficient vector and real angular `rfft`, with doubled interior bins and a
Parseval check. `F` is the model residual; an external compensating input has
sign `-F`.

Measured `run1` values:

- `Y = 0.16136971903902625`, `Z = 0.16136888012467293` (both above 0.15)
- relative motion from the unforced source baseline: `0.01355497212630123`
- inversion max/RMS: `3.3306690738754696e-16` / `6.467961689890358e-17`
- first-wave mode RMS: `3.905420761861105e-18`
- 5N and 7N mismatch from common `G`: `4.92303680460493e-15` and
  `4.867525653373672e-15`
- signed critical projection: `9.335985378541781e-06`
- forcing max/RMS: `0.0004894476732766455` / `0.00023463783849438487`
- angular power fraction at k=2: `0.9987398126554622`

The report is [bressloff-constrained-wave.json](../reports/bressloff-constrained-wave.json).
The solve and replay JSON hashes are both
`DD7B51BA4EA7F52514F700FA13FFDEB88830BCCFD3D45F5D892D3DF01DB4D46`; byte
comparison passed before promotion.

The CLI is deterministic and records reproducible commands for `--solve` and
`--replay`. It refuses canonical-field overwrite, checks all three pause
sentinels before and during GMRES, requires at least 3.4 GiB measured free RAM
and 2 GiB free disk during production operations, and requires two checks at
least 20 seconds apart with more than 5 GiB free RAM before solve launch.
BLAS/OMP/MKL threads are set to one. No global connectivity or stability claim
is made.

Tests are self-contained apart from importing the generated repository backend:

```text
python -m unittest discover -s tools -p 'test_bressloff_constrained_wave.py'
```
