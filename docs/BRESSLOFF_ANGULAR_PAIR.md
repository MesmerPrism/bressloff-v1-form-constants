# Angular pair bound

The field change lies between **0.02416% and 0.02522%** in relative RMS
(rounded outwards). Both corrected solutions meet the 10⁻¹² maximum
residual test. The fresh maxima are 8.1020 × 10⁻¹³ at N = 243 and
5.0568 × 10⁻¹³ at N = 279.

This report compares the two hash-checked corrected Figure 38 WIDER fields at
N=243 and N=279. Each archived 48-angle field is interpolated to 96 angles by
splitting the real Nyquist coefficient, then the N=243 field is Fourier
resampled to N=279. The stored correction norms are the actual RMS distances
from those interpolated fields.

The N=243 alternative is exactly `run_alternative(source, n=243, steps=4,
tolerance=1e-12, max_calls=60)`. The N=279 correction evidence is read from
the completed angular-correct report; no solve is repeated. The report records
the archive and source-field hashes, shared q and mu,
the fresh map checks, interpolation audit values, and the denominator-aware
triangle bounds.

Let B be the measured RMS difference between the two interpolations after
spatial resampling, D the finer interpolation RMS, and c and f the coarse
and fine correction RMS values. Fourier prolongation preserves RMS on the
odd spatial grids. The triangle inequality bounds the corrected relative
difference below by max(0, B − c − f)/(D + f) and above by (B + c + f)/(D − f).
The interval uses the measured norms, with no rigorous floating-point
enclosure or bound on the distance to an exact equilibrium.

The 0.1% comparison is conditional on both bounded corrections converging. It
is a finite two-cutoff diagnostic only: it is not a proof of infinite
convergence, and it makes no stability inference. The next discriminating
step is another independently archived spatial cutoff evaluated with the same
bound.

Replay:

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$env:PYTHONPATH='tools'
python tools/bressloff_angular_pair.py --fields Figure38-wider-fields.zip `
  --correct-report reports/bressloff-angular-correct.json `
  --out replay/angular-pair.json
```
