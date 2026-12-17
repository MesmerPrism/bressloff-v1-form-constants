# Two spatial modes at 495 sites and 96 orientations

At the fixed Bloch shift in the [459-site calculation](BRESSLOFF_SPATIAL_MODES_459.md)
the first signed rate was −3.863831 × 10⁻⁷ and its neighbor was
−2.119081 × 10⁻⁶. Both were negative. The calculation tracks two
specific modes and leaves the rest of the spectrum open.

## Reassemble the result

Run from the reproduction package root. Extract the generated data
archives into the matching Figure38 directories. The 1.24 archive
contains the stationary field, both vectors and their JSON records.
The 1.22 archive supplies the 459-site starting vectors. To check the
saved outputs and assemble the report, run

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:BRESSLOFF_STUDY_ROOT = (Get-Location).Path
python tools/bressloff_spatial_modes_495.py --assemble Figure38-124/spatial_modes_495 --report reports/bressloff-spatial-modes-495.json
```

The report checks the vector and field hashes, the link between
the two solves, the 459-site starting data and the earlier field
residual checks. This step reuses the saved residuals. The
[spatial comparison](BRESSLOFF_SPATIAL_STEP_495.md) accounts
separately for the uncertainty in aperture integration.

## Recompute the modes

Use a fresh copy without the two 495-site output vectors, their JSON
records or an existing checkpoint directory. Keep the 495-site
stationary field and its result record. Use the environment above and
run the commands in order, checking for convergence after each one.

```powershell
python tools/bressloff_spatial_modes_495.py --first --newton --lean --initial-decay-cap-from-warm --checkpoint-dir Figure38-124/spatial_modes_495/checkpoints/first --checkpoint-every 32 --input Figure38-124/spatial_495/m96-495.npy --warm Figure38-122/spatial_modes_459/first-459.npy --out Figure38-124/spatial_modes_495/first-495.npy --report Figure38-124/spatial_modes_495/first-495.json --max-seconds 7200
python tools/bressloff_spatial_modes_495.py --neighbor --newton --lean --initial-decay-cap-from-warm --checkpoint-dir Figure38-124/spatial_modes_495/checkpoints/neighbor --checkpoint-every 32 --input Figure38-124/spatial_495/m96-495.npy --saved Figure38-124/spatial_modes_495/first-495.npy --warm Figure38-122/spatial_modes_459/neighbor-459.npy --out Figure38-124/spatial_modes_495/neighbor-495.npy --report Figure38-124/spatial_modes_495/neighbor-495.json --max-seconds 7200
```

The solver checks the available memory and respects the PAUSE files
under Figure38-123, Figure38-124 and Figure38-125. Allow at least
5.5 GiB free before starting and keep the 3 GiB runtime floor.
After an interruption, use the same command with `--resume` only
when a validated checkpoint exists for that mode. The first run
reached a memory guard and continued from saved state. Its last
invocation used a 1,800 second cap for verification. The commands
above allow 7,200 seconds each for fresh runs. Runtime counters and
restart metadata can therefore differ.

## Numerical checks

The [Newton iteration](BRESSLOFF_SPATIAL_NEWTON.md) uses the magnitude
of the corresponding 459-site rate as the initial decay cap. The
[streamed operator](BRESSLOFF_SPATIAL_STREAM.md) already includes the
gain. The solve uses a threefold response grid and 4,698 aperture nodes.
The stationary field has a separate fivefold check.

The first mode took 235 conjugate gradient iterations. Removing its
component in the slope-weighted inner product gave the neighbor in
348 iterations. The absolute weighted overlap was 1.14 × 10⁻¹⁷.
Both the projected and full residuals of the neighbor passed the
4 × 10⁻¹² tolerance. The [independent verifier](BRESSLOFF_SPATIAL_VERIFY.md)
checked each mode in physical space and in the weighted norm with a
10⁻¹¹ tolerance. Both independent residuals were below 1.48 × 10⁻¹²
for the first mode and 3.40 × 10⁻¹⁵ for the neighbor.

```powershell
python -m unittest discover -s tools -p "test_bressloff_spatial_modes_495.py" -v
```
