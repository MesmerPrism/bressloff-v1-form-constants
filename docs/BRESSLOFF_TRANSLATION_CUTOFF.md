# Bressloff translation cutoff, study 1.25

This generated-only diagnostic asks whether the retained WIDER quadrature
support changes inside the N33/M96 all-direction shift disk
`||shift|| <= 0.000037`, using the production `searchsorted` window.

The scan streams 64 lattice points at a time.  It uses the exact affine wave
map for the 120-degree lattice and the unpadded distance

`abs(abs(u) - 10) / norm(du)`,

where `u` is the node/channel projection and `du` is its derivative with
respect to the two lattice shift coordinates.  This is a floating-point
geometry witness, not a proof of global minimality.

## Result

For N33, order 297, the closest recorded witness has unpadded distance
`1.24730534206321e-6`, hence lies inside the requested disk.  At two nearby
shifts on the same direction, separated around that crossing, the production
rule changes the witness from omitted to retained and changes the global
retained node-membership count.  The exact witness details and counts are in
`reports/bressloff-translation-cutoff.json`.

The inversion check at the upper bracket reports zero interval mismatches for
the paired `(i,j,shift)` and `(-i,-j,-shift)` scans.  N21 and N27 controls also
show a crossing inside the disk; they are controls only.

The `+/-1e-12` angular padding is kept separate.  At the N33 witness its
estimated shift scale is about `9.88e-12`, much smaller than the unpadded
distance, but this is a scale estimate rather than a rigorous bound.

There cannot be a padding-induced duplicate periodic copy on any of the three
control disks.  Direct enumeration of the N21, N27, and N33 lattice indices
gives

`min |Q sqrt(i^2 - i*j + j^2) - 10| = 0.03601757392637`.

The largest wave-radius change over a shift disk is bounded by
`Q sqrt(1.5) * 0.000037`, leaving `0.03597209515` clearance.  Therefore the
production angular interval has width at most

`2 * (asin(10/(10 + 0.03597209515)) + 1e-12) < pi`.

The interval is consequently contained in one periodic copy; the enumeration
also covers the all-node regime separately through the production
`radius <= 10` full-copy branch.

The omitted tail at the cutoff is bounded conservatively here by
`0.2 exp(-50) = 3.857e-23` per channel: quadrature mass 2 times the WIDER
prefactor 0.1 times the Gaussian value at projection 10.  The retained
symbol is only given the trivial absolute bound 0.2.  No spectral, solver,
continuum, calibration, or stability claim follows.

## Reproduction

From this directory:

```text
python tools/bressloff_translation_cutoff.py --out reports/bressloff-translation-cutoff.json
python -m unittest discover -s tools -p test_bressloff_translation_cutoff.py
```

The top-level report is `format: bressloff-translation-cutoff-v1` and includes
portable `reproducible_cli` metadata plus the required false claim flags.  The
tool has no private or machine-specific input paths and sets BLAS/OMP/MKL
thread counts to one before importing NumPy.
