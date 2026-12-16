# Figure 38 · X<Y shape exchange

This bounded N25 M48 diagnostic uses generated inputs only. The fold seed is
the archived N25 root with excess `0.0006404938980199391`, read from the fold
report. Controlled continuation supplies `.6794` (below the local fold),
`.679739`, `.72`, `.80`, `.90`, `.95`, and `.995`. The four N25 junction
controls `.995`, `.9975`, `1.0025`, and `1.005` are also loaded from the
archived junction report after SHA verification.

The primary reflection is exactly

    R u[i,j,k] = u[i, (-i-j) mod n, (-k) mod M]

implemented as the spatial index map followed by
`np.roll(u[..., ::-1], 1, axis=-1)`. The roll keeps orientation index zero
fixed. It is not a plain orientation reversal.

For each leading inversion-even shape mode the report includes its selected
parity residual, independent amplitude projection, actual 5N Jacobian
derivative residual, finite-difference 5N residual, per-vector Jacobian
commutator, and leakage outside `|i-j| <= N//2` in centered spectral indices.
Adjacent cosine matching is recorded separately for exchange-even and
exchange-odd modes. Near-equal rates remain explicitly ambiguous; modes are
not identified by amplitude rank.

At `.6794` both measured shape rates are negative, so neither measured shape
grows. The even rate brackets from negative at `.6794` to positive at
`.679739`. On the X<Y continuation the growing leading vector is
exchange-even, therefore lies in the `X,Y=Z` subspace. At the archived
ratios `.9975` and `1.0025`, both parity-specific rates cross with opposite
directions; these are the two additional brackets. The parity-specific
endpoint rates, adjacent cosines, and residual guards are retained in the
report without inferring a global connection.

No exact fold, global branch connection, or continuum stability claim is made.

## Reproduce

All paths are CLI arguments; no private or absolute path is embedded in the
tool:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
python tools/test_bressloff_shape_exchange.py
python tools/bressloff_shape_exchange.py --repo-tools tools --fold-report reports/bressloff-fold-refinement.json --fold-seed Figure38-121/fold_refinement/root-n25.npy --junction-report reports/bressloff-hexagon-junction.json --junction-dir Figure38-122/hexagon_junction --out reports/bressloff-shape-exchange.json --work Figure38-123/shape_exchange --shapes Figure38-123/shape_exchange/shapes --pause Figure38-123/PAUSE
```
