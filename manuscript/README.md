# Which roll mode crosses zero in the contoured Bressloff orientation model?

[Paper I](paper-I.tex) is a working draft for human review. The calculation
asks whether the roll gains stability at the crossing or picks up another
growing mode. The [literature review](novelty-review.md) and
[claim checklist](claim-evidence-checklist.md) explain the intended scope.
The [search record](citations/README.md) includes the screening method and
reference checks. The [journal comparison](journal-options.md) distinguishes
venues by scientific fit, format and public deposit requirements.
The [second paper outline](paper-II-outline.md) concerns empirical
discrimination between models. The [branch and damping studies](../docs/BRESSLOFF_FIGURE38_125.md)
and [spatial refinement](../docs/BRESSLOFF_FIGURE38_124.md) are separate
from the claims of Paper I.

## Numerical evidence for this draft

| Question | Results and replay |
|---|---|
| What sets the sign? | [Angular overlaps](../docs/BRESSLOFF_SELECTION.md) and [exact convolution](../docs/BRESSLOFF_TRIAD.md) |
| What crosses zero? | [Roll calculations](../docs/BRESSLOFF_EXCHANGE.md) and [bias dependence](../docs/BRESSLOFF_SCALING.md) |
| Does the aperture matter? | [Independent operator](../docs/BRESSLOFF_CROSSCHECK.md), [parity peaks](../docs/BRESSLOFF_APERTURE.md) and [nonlinear fields](../docs/BRESSLOFF_APERTURE_RUNS.md) |
| How much does the original schematic constrain? | [Normalized distances and assumptions](../docs/BRESSLOFF_FIGURE38.md) |
| What remains open? | [Two branches](../docs/BRESSLOFF_CONNECTION.md), [conditional stability](../docs/BRESSLOFF_CLOSURE.md) and [resolution](../docs/BRESSLOFF_WIDER.md) |

## Reproduce the main result

Use the [pinned numerical baseline](https://github.com/MesmerPrism/bressloff-v1-form-constants/tree/952a9e54fa46be978f601025e95fa8bc901b467d)
for the original calculations and the current review sources for the new
dense check. The pinned baseline predates this revision of the manuscript.
The review supplement includes both sets of calculation scripts. Start in
the package root and keep regenerated results separate from the references.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python tools/bressloff_roll_replication.py --out replay/roll-check.json
python tools/bressloff_exchange.py --out replay/exchange.json
python tools/bressloff_scaling.py --out replay/scaling.json --work replay/scaling
python tools/bressloff_selection.py --out replay/selection.json
python tools/bressloff_crosscheck.py --out replay/crosscheck.json
python tools/bressloff_aperture.py --out replay/aperture.json
python tools/bressloff_aperture_runs.py --out replay/aperture-runs.json
python -m unittest discover -s tools -p "test_bressloff_roll_replication.py" -v
python -m unittest discover -s tools -p "test_bressloff_paper.py" -v
```

The [dense check](../tools/bressloff_roll_replication.py) runs without
imports from the original solvers. It fixes the three 17-site cell wave
numbers and solves for the roll by cosine collocation. The transverse
matrix is congruent to the symmetric linearization. Compare the signs of
its two largest eigenvalues and the crossing gains. Its eigenvalue
magnitudes cannot be compared directly with growth rates.

The search uses 160 aperture nodes, a bracket of 1 to 10 in e/b²,
a Brent tolerance of 10⁻¹⁰ in that variable and a stationary tolerance
of 10⁻¹⁴ times the largest absolute cosine coefficient. A second check
evaluates the signs at ±0.02% of the measured excess around each root.
The script compares with the 15 coarse rows of the reference scaling
report after all searches finish. The 15 finer rows supply Table 2.

## Build

Start in the source package root. The plotting command needs Python, NumPy
and Matplotlib. The supplied reports suffice for the figures. Use a TeX
installation with pdfLaTeX, BibTeX, geometry, amsmath, amssymb, graphicx,
url and hyperref. Latin Modern and booktabs are optional.

```powershell
python tools/bressloff_paper_plots.py --out manuscript/figures
Push-Location manuscript
pdflatex -halt-on-error -interaction=nonstopmode paper-I.tex
bibtex paper-I
pdflatex -halt-on-error -interaction=nonstopmode paper-I.tex
pdflatex -halt-on-error -interaction=nonstopmode paper-I.tex
Pop-Location
```

In the complete repository the check in `tools/test_bressloff_atlas.py` compares the printed bias table
against all fifteen refined crossings. The figures come from generated
numerical reports. No source artwork is needed. The PDF, restart arrays
and generated figure PDFs are separate from the source archive.

## Review on 17 December 2026

The original 1.25 reproduction ZIP had SHA256
`2e113e21af95828119bd82a737b66d26cb494dd532a2c08ac570852a759829df`.
All 1,125 manifest entries passed verification. In a separate extraction
with Python 3.12.10, NumPy 2.5.2, SciPy 1.18.0 and Matplotlib 3.10.8,
exchange, scaling, aperture, aperture-runs and crosscheck reproduced all
stored JSON values. This used the same Windows host and numerical stack.
Reproducing selection from the archive matched every field except
`panel_transfer`, which requires separately held measurements of Figures
37 and 39. Those metrics matched in a separate local check. The Figure 38
marker centers and intervals also matched when remeasured from both
editions. The source figures and measurements used as inputs are excluded.

The dense implementation found all 15 crossings with matching directions.
The maximum relative discrepancy in excess was 1.008 × 10⁻⁷. The tests
also exercise the signed cubic branch, harmonic overlap, Table 1 and
aperture thresholds. The revised PDF has eight pages, two tables,
two original vector figures and nine references. The literature revision
attributes the threshold ratio to Matthews and distinguishes the two
parameter regimes using the measured coefficients. The additional tests
check the normalized thresholds, citation keys and presence of the review
materials in the source package.

Before submission, have an independent researcher reproduce the crossing
and assess related work, and decide the authorship, disclosure, venue and
archiving terms. The draft assigns no author names. The global connection
and continuum questions do not enter the main finite-cell claim.
