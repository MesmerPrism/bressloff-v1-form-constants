# Figure 38 · Two decaying modes change order

A branch that breaks spatial inversion can emerge when a shape
perturbation that is odd under inversion becomes neutral. We tested
two such perturbations on the X > Y arm at six gains. Translations
are also odd under inversion, so the calculation removes the two
spatial derivatives before comparing shapes.

## Continuation and mode tracking

We verified the N31 seed at 1.719946% above onset against its hash,
padded its Fourier coefficients to N45 and corrected the stationary
field at the same gain. We then stepped to 2%, 3%, 4%, 5% and 6%.
All six fields have 48 orientations. The maximum stationary residual
at 3N and 5N is below 10⁻¹². Each signed wave amplitude stays
positive, with X larger than Y.

At each step we formed the four absolute inner products between
the two previous and two current normalized modes after removing
translations. We matched the pair that maximized the sum, requiring
each overlap to exceed 0.9. The smallest matched overlap was 0.93589.
An independent check applies the 5N Jacobian to each normalized
mode and removes translations from its output. The largest residual
in this projected eigenvalue equation was below 2.57 × 10⁻¹².

| Excess gain | First mode at seed | Second mode at seed |
|---:|---:|---:|
| 1.719946% | −0.004410 | −0.007196 |
| 2% | −0.005290 | −0.007243 |
| 3% | −0.007717 | −0.007126 |
| 4% | −0.008791 | −0.006751 |
| 5% | −0.008813 | −0.006284 |
| 6% | −0.008424 | −0.005796 |

The slower-decaying mode changes identity between 2% and 3%.
The first mode at the seed is approximately even under the
[exchange reflection](BRESSLOFF_EXCHANGE_MASK.md), and the second
is approximately odd under that reflection. Both decay at every
sample. No adjacent pair brackets a zero. The test leaves open
unsampled crossings and other modes.

## Reproduction

Run from the repository root with the generated Figure38-117 data.

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/bressloff_positive_odd_extension.py `
  --study-root . `
  --work-dir Figure38-123/positive_odd_extension `
  --out reports/bressloff-positive-odd-extension.json `
  --pause-marker Figure38-122/PAUSE `
  --pause-marker Figure38-123/PAUSE
```
