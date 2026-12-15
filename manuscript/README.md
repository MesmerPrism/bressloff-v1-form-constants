# Which roll mode crosses zero in the contoured Bressloff orientation model?

[Paper I](paper-I.tex) is a working draft for human review. The calculation
asks whether the roll gains stability at the crossing or picks up another
growing mode. The [literature review](novelty-review.md) and
[claim checklist](claim-evidence-checklist.md) explain the intended scope.
The [second paper outline](paper-II-outline.md) treats the more demanding
branch and spatial-limit questions separately.

## Numerical evidence for this draft

| Question | Results and replay |
|---|---|
| What sets the sign? | [Angular overlaps](../docs/BRESSLOFF_SELECTION.md) and [exact convolution](../docs/BRESSLOFF_TRIAD.md) |
| What crosses zero? | [Roll calculations](../docs/BRESSLOFF_EXCHANGE.md) and [bias dependence](../docs/BRESSLOFF_SCALING.md) |
| Does the aperture matter? | [Independent operator](../docs/BRESSLOFF_CROSSCHECK.md), [parity peaks](../docs/BRESSLOFF_APERTURE.md) and [nonlinear fields](../docs/BRESSLOFF_APERTURE_RUNS.md) |
| How much does the original schematic constrain? | [Normalized distances and assumptions](../docs/BRESSLOFF_FIGURE38.md) |
| What remains open? | [Two branches](../docs/BRESSLOFF_CONNECTION.md), [conditional stability](../docs/BRESSLOFF_CLOSURE.md) and [resolution](../docs/BRESSLOFF_WIDER.md) |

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

The check in `tools/test_bressloff_atlas.py` compares the printed bias table
against all fifteen refined crossings. The figures come from generated
numerical reports. No source artwork is needed. The PDF, restart arrays
and generated figure PDFs are separate from the source archive.

## Build review on 13 December 2026

Built with MiKTeX pdfLaTeX and BibTeX in an isolated output directory. The
final pass produced seven pages with four references, two tables and two
vector figures. Page renders were inspected. No unresolved citations,
undefined references, missing figures or overfull boxes remained.

Before submission, check the sign convention against the typeset equations
and author manuscript, have an independent researcher reproduce the crossing
and assess related work, and decide the authorship, disclosure, venue and
archiving terms. The draft assigns no author names. The global connection
and continuum questions do not enter the main finite-cell claim.
