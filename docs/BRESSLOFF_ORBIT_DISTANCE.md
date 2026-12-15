# Bressloff orbit-distance bracket

The relative RMS distance after minimizing over all 12 hexagonal lattice
actions and all translations lies in [0.6095560, 0.6095735] at 10% and
[0.6128789, 0.6128964] at 10.4991428047% above onset. These floating-point
bounds apply to N45, M48 fields. They leave open a connection elsewhere.

The spatial action uses `R=[[1,-1],[1,0]]` and `F=[[1,-1],[0,-1]]`, with
`R**turn` for handedness `+1` and `R**turn @ F` for handedness `-1`, for
`turn=0..5`. The channel permutation is
`handed*(arange(M)-turn*M//3) mod M`. Fourier coefficients are transformed
by integer indices without wrapping. Modes beyond the reference square
contribute to the candidate norm and have zero correlation with the reference.

For each action, the real translation correlation is a trigonometric
polynomial formed from `fft2(norm="forward")` coefficients. Signed frequencies are embedded modulo the 1024²
sampling grid, including the negative frequencies. The sampled maximum
and a local refinement both supply lower bounds on the true maximum.
The upper bound adds to the sampled maximum the Taylor remainder at the true maximum (zero
gradient), bounded by
`sum(abs(cij)*(abs(i)+abs(j))**2) * 0.5*(pi/p)**2`. Distances use the two
unmodified full field norms and are divided by the reverse-field RMS.

The global bracket takes the minimum of each endpoint independently
over the twelve actions. Reproduce from the repository root with one thread.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_orbit_distance.py --root . `
  --switched10 "Figure38-115/switched-45-10.npy" `
  --switched-refined "Figure38-115/switched-45-refined.npy" `
  --connection-folder "Figure38-connection" `
  --reverse-endpoint "Figure38-116/matched_extension/reverse-45-endpoint.npy" `
  --out replay/bressloff-orbit-distance.json
python -m unittest discover -s tools -p 'test_bressloff_orbit_distance.py'
```

The report records input SHA-256 values, gains, the exact 10% reverse state
loaded through `bressloff_connection.load_high(None, folder, 45, 0,
"reverse")`, both comparison brackets, and the unresolved next step.
