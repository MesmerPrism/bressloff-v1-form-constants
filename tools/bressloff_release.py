"""Build the offline classical atlas and its deterministic research source archive."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
NAME="Bressloff-reproduction-1.25"
ATLAS=("emergence","late","registration","domains","sidebands","relaxation","bridge","transients","match",
       "period","episode-grid","detuning","competition","oblique","alignment","third","retinal","editions","exchange","hexagon","rectangle",
       "center","basin","multicell","bias","continuation","angular","periodic","first","curvature","beyond","roll-limit")
STUDIES=ATLAS+("selection","twomode","stencil","concordance","holdout","refinement","audit",
               "sampling","endpoint","paths","arc","arc-grid","arc-refinement","arc-stability","arc-mirror",
               "arc-turn99","oversample","oversample-stability","bandwidth","bandwidth-stability","double","sectors",
               "longwave","translations","orientation-stability","gaps","neutrality",
               "spatial-rates","figure38","filter","annulus","closure","connection","guard","continuum","joint",
               "crosscheck","aperture","aperture-runs","triad","scaling","wider",
               "phase-bridge","roll-bridge","odd-switch","tail-control","resolvent","tail-trial")
NEW_114_STUDIES=("odd-trace","switch-stability","phase-path","odd-arc","odd-endpoint",
                 "positive-extension","tail-envelope","translation-form","shift-increment",
                 "angular-defect","angular-correct","angular-pair","phase-turn","odd-compare")
NEW_115_STUDIES=("angular-fields","angular-waves","angular-sampling","angular-rate",
                 "angular-envelope","schur-screen","coupling-witness","switched-arc",
                 "switched-growth","switched-eigenpair","switched-refined","angular-krylov")
NEW_116_STUDIES=("angular-polish","angular-neighbor","switched-forward","switched-modes",
                 "matched-extension","schur-positive","schur-modes","mode-transfer",
                 "rate-budget","mode-bridge","orbit-distance","matched-forward")
NEW_117_STUDIES=("branch-tangents","positive-match","secondary-modes","spatial-field",
                 "spatial-pair","rank-reduction","mixed-plane","omitted-modes","frozen-transfer",
                 "tail-convolution","field-recheck","neighbor-budget")
NEW_118_STUDIES=("spatial-351","angular-120","spatial-modes-351","angular-modes-120",
                 "neighbor-243","branch-minimum","orbit-tangent","orbit-bounds","refinement-budget")
NEW_119_STUDIES=("spatial-387","spatial-modes-387","angular-279","angular-modes-279",
                 "branch-angular","branch-crossing","pair-rotation","shift-count","cross-budget")
NEW_120_STUDIES=("spatial-423","spatial-modes-423","spatial-step","spatial-tail",
                 "branch-zero","positive-odd","odd-onset","schur-action",
                 "schur-reference","schur-spectrum","schur-refinement")
NEW_121_STUDIES=("fold-refinement","fold-angular","fold-normal-form","schur-gap",
                 "schur-patch","schur-window","window-refinement","gap-scan",
                 "spatial-backtest","forecast-score")
NEW_122_STUDIES=("hexagon-junction","gap-extension","translation-expansion",
                 "spatial-459","spatial-modes-459","spatial-step-459","spatial-holdout",
                 "junction-angular","positive-even","translation-window","translation-refinement")
NEW_123_STUDIES=(
    "shape-exchange","transverse-arm","exchange-refinement",
    "exchange-mask","positive-odd-extension","positive-odd-high",
    "positive-odd-refined","positive-odd-endpoint","positive-odd-quadrature",
    "positive-even-high","translation-parity","translation-cubic",
    "translation-weighted","translation-inner","schur-27",
    "translation-27","angular-459","angular-modes-459",
    "angular-budget-459","even-cluster")
NEW_124_STUDIES=(
    "positive-even-bridge","even-low-cluster","positive-odd-bandwidth",
    "even-bandwidth","schur-fft","schur-33",
    "translation-33","spatial-495","spatial-modes-495","spatial-step-495",
)
NEW_125_STUDIES=(
    "constrained-path","constrained-response","constrained-gains",
    "constrained-refinement","constrained-harmonics","constrained-wave",
    "spatial-forecast-495","spatial-score-495","constrained-wave-99","wave-origin",
    "translation-origin","translation-polish","roll-bend",
    "roll-curvature","translation-outer","roll-prediction",
    "roll-anchor","translation-edge","translation-increment",
    "translation-cutoff","midpoint-extension","aligned-midpoint",
    "midpoint-match","midpoint-refinement","translation-moment",
    "translation-rank","translation-relative","midpoint-segment",
    "translation-alignment","midpoint-geometry","translation-transfer",
    "midpoint-tube","spatial-field-shell","translation-inner-transfer",
    "midpoint-parity","midpoint-damping","midpoint-even-path",
    "midpoint-validation",
)
STUDIES += NEW_114_STUDIES + NEW_115_STUDIES + NEW_116_STUDIES + NEW_117_STUDIES + NEW_118_STUDIES + NEW_119_STUDIES + NEW_120_STUDIES + NEW_121_STUDIES + NEW_122_STUDIES + NEW_123_STUDIES + NEW_124_STUDIES + NEW_125_STUDIES


def study_files(studies):
    files=[]
    for study in studies:
        stem=study.replace("-","_")
        files.extend((f"reports/bressloff-{study}.json",
                      f"tools/bressloff_{stem}.py",
                      f"tools/test_bressloff_{stem}.py",
                      f"docs/BRESSLOFF_{stem.upper()}.md"))
    return tuple(files)


def required_114_files():
    return ("docs/BRESSLOFF_FIGURE38_114.md","docs/BRESSLOFF_PHASE_PLOT.svg",
            "tools/bressloff_phase_plot.py","tools/test_bressloff_phase_plot.py") + study_files(NEW_114_STUDIES)


def required_115_files():
    return ("docs/BRESSLOFF_FIGURE38_115.md","tools/bressloff_response_ritz.py",
            "reports/bressloff-angular-krylov-fine.json",
            "tools/test_bressloff_response_ritz.py","tools/test_bressloff_bloch_metric.py") + study_files(NEW_115_STUDIES)


def required_116_files():
    return ("docs/BRESSLOFF_FIGURE38_116.md","reports/bressloff-angular-neighbor-fine.json") + study_files(NEW_116_STUDIES)


def required_117_files():
    return ("docs/BRESSLOFF_FIGURE38_117.md",) + study_files(NEW_117_STUDIES)


def required_118_files():
    return ("docs/BRESSLOFF_FIGURE38_118.md",) + study_files(NEW_118_STUDIES)


def required_119_files():
    return ("docs/BRESSLOFF_FIGURE38_119.md",) + study_files(NEW_119_STUDIES)


def required_120_files():
    return ("docs/BRESSLOFF_FIGURE38_120.md",) + study_files(NEW_120_STUDIES)


def required_121_files():
    return ("docs/BRESSLOFF_FIGURE38_121.md",) + study_files(NEW_121_STUDIES)


def required_122_files():
    return ("docs/BRESSLOFF_FIGURE38_122.md",) + study_files(NEW_122_STUDIES)


def required_123_files():
    return ("docs/BRESSLOFF_FIGURE38_123.md",) + study_files(NEW_123_STUDIES)


def required_124_files():
    return (
        "docs/BRESSLOFF_FIGURE38_124.md",
        "tools/bressloff_spatial_newton.py",
        "tools/test_bressloff_spatial_newton.py",
        "docs/BRESSLOFF_SPATIAL_NEWTON.md",
        "tools/bressloff_spatial_stream.py",
        "tools/test_bressloff_spatial_stream.py",
        "docs/BRESSLOFF_SPATIAL_STREAM.md",
        "tools/bressloff_spatial_verify.py",
        "tools/test_bressloff_spatial_verify.py",
        "docs/BRESSLOFF_SPATIAL_VERIFY.md",
    ) + study_files(NEW_124_STUDIES)


def required_125_files():
    return (
        "docs/BRESSLOFF_FIGURE38_125.md",
        "tools/test_bressloff_figure38_125.py",
        "tools/bressloff_midpoint_bernstein.py",
        "tools/test_bressloff_midpoint_bernstein.py",
        "docs/BRESSLOFF_MIDPOINT_BERNSTEIN.md",
        "tools/bressloff_midpoint_interval.py",
        "tools/test_bressloff_midpoint_interval.py",
        "docs/BRESSLOFF_MIDPOINT_INTERVAL.md",
        "tools/bressloff_midpoint_coercivity.py",
        "tools/test_bressloff_midpoint_coercivity.py",
        "docs/BRESSLOFF_MIDPOINT_COERCIVITY.md",
        "tools/bressloff_midpoint_radius.py",
        "tools/test_bressloff_midpoint_radius.py",
        "docs/BRESSLOFF_MIDPOINT_RADIUS.md",
    ) + study_files(NEW_125_STUDIES)


def missing_required_files():
    required = (required_114_files()+required_115_files()+required_116_files()+
                required_117_files()+required_118_files()+required_119_files()+required_120_files()+required_121_files()+required_122_files()+
                required_123_files()+required_124_files()+required_125_files())
    return tuple(name for name in required if not (ROOT/name).is_file())


def bundle():
    def read(name):
        return (ROOT/"viewer"/("reproduction."+name)).read_text(encoding="utf-8")
    page=read("html")
    script=read("js")
    if re.search("</script",script,re.I):
        raise ValueError("Script cannot be embedded")
    data=[]
    for stem in ATLAS:
        report=json.loads((ROOT/"reports"/f"bressloff-{stem}.json").read_bytes())
        if report["calibration_claim_allowed"] or report["model_family"]!="bressloff_orientation_hypercolumn":
            raise ValueError("Unexpected atlas source")
        data.append(report)
    safe=json.dumps(data,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    page=page.replace('<link rel="stylesheet" href="reproduction.css">',"<style>"+read("css")+"</style>")
    page=page.replace('<a href="index.html">Simulator</a><a href="validation.html">Other models</a>',"")
    page=page.replace('<script src="reproduction.js"></script>',
                      '<script type="application/json" id="atlasData">'+safe+'</script>\n'
                      '<script>'+script+'</script>')
    if 'script src=' in page or 'href="reproduction.css"' in page or 'id="atlasData"' not in page:
        raise ValueError("Unresolved standalone dependencies")
    return page.encode()


def orientation_lab():
    folder=ROOT/"viewer"/"orientation-gpu"
    def read(name):
        return (folder/name).read_text(encoding="utf-8")
    page=read("index.html").replace('<link href="style.css" rel="stylesheet">',
                                   "<style>"+read("style.css")+"</style>")
    scripts=[]
    for name in ("model.js","gpu.js","app.js"):
        js=read(name)
        tag=f'<script defer src="{name}"></script>'
        if re.search("</script",js,re.I) or page.count(tag)!=1:
            raise ValueError(f"Cannot inline {name}")
        scripts.append("<script>"+js+"</script>")
        page=page.replace(tag,"")
    page=page.replace("See the included README for units and numerical checks.",
                      "The research archive includes the solver tests.")
    return page.replace("</body>","\n".join(scripts)+"\n</body>").encode()


def sources():
    missing=missing_required_files()
    if missing:
        raise FileNotFoundError("Required snapshot files missing: "+", ".join(missing))
    files=["NOTICE.md","LICENSE","rust-v1-sim/Cargo.toml","rust-v1-sim/Cargo.lock",
           "tools/recreations.py","reports/recreation-checks.json",
           "tools/stability_targets.py","tools/test_emergence.py","tools/test_stencil.py",
           "reports/paper-calibration.json","reports/figure-targets/bressloff-generated-stills.json",
           "reports/figure-targets/README.md","docs/stability.md",
           "viewer/index.html","viewer/app.js","viewer/styles.css","viewer/experiments.js"]
    files.extend(required_114_files())
    files.extend(required_115_files())
    files.extend(required_116_files())
    files.extend(required_117_files())
    files.extend(required_118_files())
    files.extend(required_119_files())
    files.extend(required_120_files())
    files.extend(required_121_files())
    files.extend(required_122_files())
    files.extend(required_123_files())
    files.extend(required_124_files())
    files.extend(required_125_files())
    files.extend(f"reports/bressloff-{s}.json" for s in STUDIES)
    files.extend("viewer/orientation-gpu/"+name for name in (
        "index.html","style.css","app.js","gpu.js","model.js","README.md",
        "app.test.cjs","model.test.cjs","check_reference.py"))
    files.extend("manuscript/"+name for name in (
        "paper-I.tex","paper-I.bib","README.md","novelty-review.md",
        "claim-evidence-checklist.md","paper-II-outline.md","journal-options.md",
        "citations/README.md","citations/screen.csv","citations/verified.jsonl"))
    files.extend(f"viewer/reproduction.{ext}" for ext in ("html","css","js"))
    for glob in ["rust-v1-sim/src/**/*.rs","rust-v1-sim/tests/*.rs",
                 "tools/bressloff_*.py","tools/test_bressloff_*.py","docs/BRESSLOFF_*.md"]:
        files.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(glob))
    result={}
    for name in sorted(set(files)):
        path=ROOT/name
        if not path.resolve().is_relative_to(ROOT.resolve()) or "private" in path.parts:
            raise ValueError(name)
        raw=path.read_bytes()
        if path.suffix==".json":
            json.loads(raw)
        result[name]=raw.replace(b"\r\n",b"\n")
    return result


def release(out):
    files=sources()
    html=bundle()
    files[NAME+".html"]=html
    lab_name="Bressloff-orientation-lab-1.25.html"
    files[lab_name]=orientation_lab()
    files["README.md"]=("""# Bressloff reproduction package 1.25

Start with [the Figure 38 results](docs/BRESSLOFF_FIGURE38_125.md) for the
conditional branch segment and the test of fourteen forecasts.
See [1.24](docs/BRESSLOFF_FIGURE38_124.md) for the refined damping estimates,
the stationary field and two tracked decay rates at 495 sites.

The numerical reports and tests are included here. For calculations
that read saved fields, extract Figure38-124.zip and Figure38-125.zip
into separate directories named Figure38-124 and Figure38-125 in the
package root. Follow each study's instructions for earlier data archives.
For example, the 495-site calculations also use starting vectors from
Figure38-122. Use a separate working copy when regenerating reports
so that the original manifest remains verifiable.

See [1.23](docs/BRESSLOFF_FIGURE38_123.md) for the upper positive arm,
long-wavelength damping and angular refinement.
See [1.22](docs/BRESSLOFF_FIGURE38_122.md) for the hexagon junction,
translation tests and preceding spatial refinement.
See [1.21](docs/BRESSLOFF_FIGURE38_121.md) for the preceding fold, gap and
forecast checks.
See [1.20](docs/BRESSLOFF_FIGURE38_120.md) for the preceding Schur-spectrum and spatial-tail checks.
See [1.19](docs/BRESSLOFF_FIGURE38_119.md) for the combined resolution tests and branch comparisons.
See [1.18](docs/BRESSLOFF_FIGURE38_118.md) for the preceding independent refinements.
For the starting fields, see [the matched branches and spatial stability tests](docs/BRESSLOFF_FIGURE38_117.md).
The [1.16 comparison](docs/BRESSLOFF_FIGURE38_116.md) establishes the
starting fields and error estimates for these calculations.
The [previous comparison](docs/BRESSLOFF_FIGURE38_115.md) describes the
finite-grid instability and the first pair of 96-orientation fields.
The [previous Figure 38 study](docs/BRESSLOFF_FIGURE38_114.md) summarizes the
branch and stability checks. See the [phase plot](docs/BRESSLOFF_PHASE_PLOT.svg)
for the turn along the switched branch. Replaying the larger field checks
requires the separate generated field archives described in the study.

Open [Orientation field](viewer/orientation-gpu/index.html) to run the
interactive GPU experiment. See [the draft manuscript](manuscript/README.md)
for build and review instructions. The [bias sweep](docs/BRESSLOFF_SCALING.md)
compares measured roll thresholds with the cubic equations. The
[phase test](docs/BRESSLOFF_TRIAD.md) and [wider grids](docs/BRESSLOFF_WIDER.md)
address separate branch and resolution questions. See also the
[operator check](docs/BRESSLOFF_CROSSCHECK.md), [aperture scan](docs/BRESSLOFF_APERTURE.md)
and [nonlinear trajectories](docs/BRESSLOFF_APERTURE_RUNS.md).

The [joint spatial and aperture study](docs/BRESSLOFF_JOINT.md)
corrects both fine-grid fields with a wider angular rule and
retests the weak disturbance at exactly the same wave vector.

Start with the [Figure 38 branch connection](docs/BRESSLOFF_CONNECTION.md).
The [finite-shift analysis](docs/BRESSLOFF_CLOSURE.md) and
[near-zero calculation](docs/BRESSLOFF_ANNULUS.md) cover complementary
parts of the wave-vector domain. See the [polynomial controls](docs/BRESSLOFF_GUARD.md)
and [continuum checks](docs/BRESSLOFF_CONTINUUM.md) for their limits.
The [quantitative comparison with Figure 38](docs/BRESSLOFF_FIGURE38.md)
explains why the original schematic has no absolute gain calibration.
The [finite-wave bounds](docs/BRESSLOFF_GAPS.md),
[spatial convergence](docs/BRESSLOFF_SPATIAL_RATES.md) and
[translation symmetry](docs/BRESSLOFF_NEUTRALITY.md) concern the corrected numerical field.
The [polynomial check](docs/BRESSLOFF_FILTER.md) tests their spectral gap assumptions.
See also the [Figure 38 directional study](docs/BRESSLOFF_LONGWAVE.md),
[orientation refinement](docs/BRESSLOFF_ORIENTATION_STABILITY.md) and
[translation checks](docs/BRESSLOFF_TRANSLATIONS.md).
The [larger-domain study](docs/BRESSLOFF_SECTORS.md) gives the earlier comparison.
It extends the [two-cell check](docs/BRESSLOFF_DOUBLE.md) to additional
directions, longer periods and finer spatial grids.
See the [spatial and angular resolution check](docs/BRESSLOFF_BANDWIDTH.md)
and [one-cell stability comparison](docs/BRESSLOFF_BANDWIDTH_STABILITY.md).
These extend the [Figure 38 sampling check](docs/BRESSLOFF_OVERSAMPLE.md)
and [earlier stability results](docs/BRESSLOFF_OVERSAMPLE_STABILITY.md).
The five solutions of the original 99-site equations converge to the
same pattern when the response is sampled twice as densely on each axis.
The [earlier turn](docs/BRESSLOFF_ARC_TURN99.md) and
[growth measurements](docs/BRESSLOFF_ARC_STABILITY.md) remain available
for comparison. The spatial limit is open.
The [previous Figure 38 study](docs/BRESSLOFF_FIGURE38_FOLLOWUP.md) covers the
[phase bridge](docs/BRESSLOFF_PHASE_BRIDGE.md),
[roll bridge](docs/BRESSLOFF_ROLL_BRIDGE.md), [odd switch](docs/BRESSLOFF_ODD_SWITCH.md),
[tail control](docs/BRESSLOFF_TAIL_CONTROL.md), [resolvent](docs/BRESSLOFF_RESOLVENT.md),
and [tail trial](docs/BRESSLOFF_TAIL_TRIAL.md). The global branch connection
and stability in the continuum remain open questions.
The interactive atlas remains at version 1.6.
Open **Bressloff-reproduction-1.25.html** in a browser. It works offline.
See Robustness for the domain and branch tests. Human images compares
fixed model patterns with aggregate measurements of archived recreations.
The [reproduction report](docs/BRESSLOFF_REPRODUCTION.md) describes the
model choices, results, commands, limitations and links to the papers.

This is a research snapshot of the classical studies and the Rust source
crate. The simulator entry page and scripts are included for the Rust
server tests. Other lab pages require the full checkout.
The archive omits the rest of the website, unrelated report data, external
references, private source material and full upstream notebook. Some links
in earlier project notes point to those separate resources. Start with the
offline file. All its input reports are included. To compute new
random starts, run the Rust server as described in docs/BRESSLOFF_BRIDGE.md.

Check file integrity with python tools/bressloff_release.py --verify.
The manifest excludes itself. No compilation or external data are required
to inspect the results. Recomputing image comparisons requires separate
authorized inputs. See LICENSE and NOTICE.md for attribution.
""").encode()
    files["SHA256SUMS"]=("".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                      for k,v in sorted(files.items()))).encode()
    out.mkdir(exist_ok=True,parents=True)
    (out/(NAME+".html")).write_bytes(html)
    (out/lab_name).write_bytes(files[lab_name])
    with ZipFile(out/(NAME+".zip"),"w") as archive:
        for name,value in sorted(files.items()):
            entry=ZipInfo(NAME+"/"+name,(2026,12,15,0,0,0))
            entry.create_system=3
            entry.external_attr=0o100644<<16
            archive.writestr(entry,value,compress_type=ZIP_DEFLATED,compresslevel=9)
    print(f"Exported {len(files)} files")


def verify(folder):
    lines=(folder/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("Empty manifest")
    for line in lines:
        digest,name=line.split("  ",1)
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError("Manifest error for "+name)
    print(f"Verified {len(lines)} files")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    opts=cli.add_mutually_exclusive_group(required=True)
    opts.add_argument("--out",type=Path)
    opts.add_argument("--verify",action="store_true")
    args=cli.parse_args()
    if args.verify:
        verify(ROOT)
    else:
        release(args.out)
