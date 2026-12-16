# Bressloff positive odd N63 refinement

This is a finite-grid generated diagnostic using the checked 6% N45 positive
inversion-even field as input. The field was Fourier-padded to N63 and
corrected at gains 6%, 7%, 8%, 9%, and 10% with one numerical process and
single BLAS/OMP/MKL threads.

The two translation-removed inversion-odd modes are returned in decreasing
odd-sector rate order. The +6% identity anchor is computed specifically from
the prior report's `states[-1]` (+6%) `rates_by_identity` and exchange
correlations; it yields permutation `[1, 0]`. Both exchange signs match and
the two rate relative errors are 0.1394% and 0.0970%, below the 1% limit.
Later states use maximum-sum quotient overlap assignment. Full
per-state controls, returned modes, identities, assignments, residuals,
overlaps, exchange correlations, and SHA-256 values are in the JSON report.

The 3N and 5N stationary/independent residual checks, phase and amplitude
guards, translation rank/null checks, quotient residuals, translation overlaps,
and physical probe checks use the installed control thresholds unchanged. The
positive-arm amplitudes satisfy X>Y at every passing state and product phase
is finite and near zero; these are finite measured diagnostics, not exact
neutrality claims. Translation pinning is also finite: the largest saved
translation-null Jacobian residuals are 1.8619535987116616e-11 and
1.2024912018217916e-11, below the 2e-10 control. The exchange signs remain
opposite by returned rank and all accepted rates remain negative, so no saved
rate sign change is observed. The 6% through 9% states pass. At 10%, the measured residuals are:

| check | measured | limit |
|---|---:|---:|
| 3N stationary | 3.019806626980426e-14 | 1e-12 |
| 3N independent | 3.039235529911366e-14 | 1e-12 |
| 5N stationary | 7.651657085716579e-12 | 1e-12 |
| 5N independent | 7.651490552262885e-12 | 1e-12 |

Therefore 10% is recorded as a failed acceptance state; no tolerance was
relaxed and no branch claim is made. The checked source SHA-256 is
`f3add75f081fa64dd0b51aec2f2dc352810a5510caf80fc0098b4b4afb0a5572`.
