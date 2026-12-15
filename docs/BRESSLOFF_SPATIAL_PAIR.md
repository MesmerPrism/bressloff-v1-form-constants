# Figure 38 · Two nearby rates on a finer spatial grid

At N315 with 96 orientation channels, both selected modes decay at the
weak oblique shift. The shift, bias, q and gain are the same as in the
[earlier comparison](BRESSLOFF_RATE_BUDGET.md). The response is sampled on a
945 × 945 grid and the aperture uses 2,962 nodes. The
[stationary field](BRESSLOFF_SPATIAL_FIELD.md) was corrected first.

| Mode | Rate | Independent metric residual | Overlap with N279 |
|---|---:|---:|---:|
| Slow | −3.87488410 × 10⁻⁷ | 3.13 × 10⁻¹² | 0.99978150 |
| Neighbor | −2.12702926 × 10⁻⁶ | 2.39 × 10⁻¹² | 0.99977646 |

The solver starts from centered N279 Fourier coefficients extended by
zeros to N315. It computes a Ritz pair of 2I + J and subtracts the identity
shift of two. For the second mode, the solver projects away the first
in the response-slope metric. The residuals before and after restoring
the removed direction are 2.472027 × 10⁻¹² and 2.472034 × 10⁻¹².
The independent check applies the original operator in physical space.
Overlap in the table is the absolute Euclidean cosine with the original
1.16 vectors after embedding, without assuming complete eigenvalue ordering.

The slow rate changed by 0.10947% relative to the N315 rate. The
[report](../reports/bressloff-spatial-pair.json) uses the sum of the two
metric residuals in the numerator and adjusts the finer denominator for its
own uncertainty. The resulting 0.10858% to 0.11035% interval remains above
the 0.1% benchmark. Repeating the [integration test](BRESSLOFF_MODE_TRANSFER.md)
with the N315 mode and a 10N reference response grid gives a total spectral
radius of uncertainty of 5.741 × 10⁻¹² at N315. Including the N279 allowance
gives 0.10710% to 0.11183%. Both comparisons condition on the respective
stationary fields and retained spatial bands.

The original N279 neighbor residual of 2.71 × 10⁻⁸ leaves an interval
from zero to 1.415% in that comparison. See the [tighter N279 check](BRESSLOFF_NEIGHBOR_BUDGET.md)
for a separate calculation with a smaller solver tolerance.

## Reproduction

Use the generated fields and vectors in their respective directories.
Run the two solves in order. The second requires the verified first
mode, and both require the field's adjacent `result.json`.

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python tools/bressloff_spatial_pair.py --first `
  --input Figure38-117/spatial_field/m96-315.npy `
  --warm Figure38-116/angular_polish/tight-279.npy `
  --out Figure38-117/spatial_pair/first-315.npy `
  --report Figure38-117/spatial_pair/first-315.json `
  --max-seconds 3600
python tools/bressloff_spatial_pair.py --neighbor `
  --input Figure38-117/spatial_field/m96-315.npy `
  --saved Figure38-117/spatial_pair/first-315.npy `
  --warm Figure38-116/angular_neighbor/neighbor-279.npy `
  --out Figure38-117/spatial_pair/neighbor-315.npy `
  --report Figure38-117/spatial_pair/neighbor-315.json `
  --max-seconds 3600
python tools/bressloff_spatial_pair.py --assemble Figure38-117/spatial_pair `
  --report reports/bressloff-spatial-pair.json
```

Assembly reads the mode reports, saved vectors, field and N279 references.
It recomputes the continuous integration budget. If only the first mode is
available, it omits the pair statistics and marks the report as partial.
