# Independent WIDER translation-form trial

This is a finite-field diagnostic for the corrected WIDER fields at N=243
and N=279. It is not a continuum stability or physical translation-neutrality
claim.

The trial uses the native WIDER shift verbatim:

    [0.009003755154396532, 0.004017676080134898]

It is not converted, normalized, or rescaled. The response-coordinate basis is
t_i = d_i u and z_i = slope * t_i; the Gram convention is
Gram_ij = <t_i,z_j>. The signed complex Fourier action is
D = local + lateral, and the form is Gram - mu <z_i,D z_j>.

## Evidence

The corrected field hashes accepted by the replay are:

| field | SHA-256 | projected residual | lifted residual |
|---|---|---:|---:|
| corrected-243.npy | 8beb6f0dca5637ea3ba913ab4580ed3bab932095fed5807d24a2488cec2f7edb | 4.61e-13 | 8.51e-4 |
| corrected-279.npy | 0532d64a92f788f26bf9c977f123ddbed7ce68a03f0b48fe1cb2f1895b87eb64 | 2.74e-13 | 7.25e-4 |

The projected q=0 generalized minima are -8.55e-14 and -8.73e-15
for N=243 and N=279, respectively, so the projected form nearly
vanishes at zero shift. At the supplied nonzero shift, the compressed minima
are 9.71e-7 and 9.69e-7. The lifted nominal values and their lower/upper
remainder intervals are in the JSON report; they are not physical growth
rates.

The lifted nominal is assembled as compressed q minus mu times the
difference between full and compressed local Grams. The high lateral
remainder uses the high-z Gram with +/- tau; the low retained part also
includes the stated WIDER quadrature error. The lifted residual is a separate
256-node residual-only check; compressed forms use the WIDER schedule order.

All arrays remain real. FFTs are processed in angular chunks of four channels;
only small complex FFT work buffers are created. The real-trial 2x2 forms keep
their symmetric real parts; omitted imaginary components are roundoff and are
reported in machine-readable metadata. The high-z and quadrature remainder is
conservative.

## Terminology and negative lifted intervals

The quantities labelled “projected residual” and “lifted residual” are
translation-derivative defects, namely defects involving `J t`; they are not
residuals of the undifferentiated stationary equation `F(u)`. The lifted value
uses a 256-node lateral diagnostic and is not aperture-resolved, so it cannot
stand in for an aperture-resolved lifted residual or a full-Jacobian check.

The measured negative lifted intervals at zero and nonzero shift are negative
values of this frozen translation-trial form. They do not imply a negative
full-spectrum eigenvalue, a physical instability, loss of translation
neutrality, or a continuum claim. Compressed q=0 cancellation and a lifted
negative interval must be interpreted separately.

## Replay

The allowed Figure38-generated field archive was extracted into an individual
temporary directory. With that directory as <WIDER-fields>:

    $env:OPENBLAS_NUM_THREADS="1"
    $env:OMP_NUM_THREADS="1"
    $env:MKL_NUM_THREADS="1"
    python tools\bressloff_translation_form.py --field-root <WIDER-fields> --out reports\bressloff-translation-form.json

Focused verification:

    python tools\test_bressloff_translation_form.py
    python -m py_compile tools\bressloff_translation_form.py tools\test_bressloff_translation_form.py
    git diff --check

## Limits and next discriminating step

This supports only a hash-checked, finite, fixed-direction numerical
diagnostic. It does not establish a continuum limit, a physical instability,
or exact translation neutrality for the discretized collocation field. The
next discriminating step is to regenerate an independent corrected WIDER field
at the next retained cutoff and repeat this same signed-form comparison with
the identical verbatim shift and residual accounting.
