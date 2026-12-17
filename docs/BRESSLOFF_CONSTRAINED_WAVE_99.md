# Figure 38-125 constrained first-wave N99 diagnostic

This N99/M48 diagnostic uses only the generated repository backend through
`bressloff_oversample`. It uses `Hexagon("even", 99, 48)`,
`Padded(h,495,.06)` for the common 5N response, and
`independent_rhs(Padded(h,693,.06), field)` for the independent 7N check.

The source and seed are loaded from `--root`:

- `Figure38-connection/forward-99-8.npy`, SHA-256
  `aa102bb0cfc09daa56da4249d367b0e9d48675a66ad5e050e9b4f68e949804b2`;
- `Figure38-125/constrained_response/projected-99.npy`, SHA-256
  `0b3a2576d5482f2791e23b5f1f0462374e9989d973f797c584bf3c21da1aa93f`.

`--data-root` stores only the canonical output
`Figure38-125/constrained_wave/absent-99.npy`. The projection applies
`ov.b.even` to spatial axes, FFTs axes `(0,1)`, zeros only `z[1,0,:]` and
`z[-1,0,:]`, then inverse-transforms to real values. The projected Newton
operator and preconditioner are `PJP + (I-P)` and `PMP + (I-P)`, with the
backend preconditioner called by `.matvec(p_value.ravel())`.

The unprojected 5N residual is converted to the full 48-angle cosine forcing
`G = 2*cos(x)*Re(fft2(F5,norm="forward")[1,0,:])`. The independent 7N
residual must match the same `G` to `1e-12`. Angular power reuses the verified
sibling helper: it uses the spatial first-wave coefficient vector, real
angular `rfft`, doubled interior bins, and a Parseval equality check.
Reports include amplitudes, actual-source motion, critical signed projection,
angular coefficient/power data, inversion and wave RMS, signs (`F` versus
external compensation `-F`), digests, paths, and reproducible CLI strings.

The solve gate requires all pause markers to be absent, more than 6.25 GiB
free RAM on checks 20 seconds apart, more than 2 GiB free disk, one BLAS/OMP/
MKL thread, at least 4 GiB free RAM throughout, and process peak/current
working set below 1.8 GiB. Failures occur before output writes. No global
branch, connectivity, or stability conclusion is made.

Measured `fine/run1` results: Y=`0.16136983704646932`,
Z=`0.16136983612526667`, actual-source relative motion=`0.01353593359707157`,
inversion max/RMS=`3.3306690738754696e-16`/`6.760374382346752e-17`, and
first-wave mode RMS=`3.23467741282192e-18`. Common-forcing mismatches were
`6.431975178161631e-15` at 5N and `6.404219602546002e-15` at independent 7N.
The signed critical projection was `9.338210759973528e-06`; angular power at
k=2 was `0.9987391266708335`, with Parseval sum
`2.7530599738774253e-08` versus mean coefficient square
`2.753059973877426e-08`.

The canonical N99 field SHA-256 is
`ccbdd399dad21ddb21980512b7d63698148fa1a50c74587d41a9c00dacb77123`.
The solve/replay JSONs are byte-identical with SHA-256
`9250A1D3D7C38C97E844B867034913A25832D41158B2A0741E78DAAA2C7C053E`.

Run the self-contained tests first:

```text
python -m unittest discover -s tools -p 'test_bressloff_constrained_wave_99.py'
```
