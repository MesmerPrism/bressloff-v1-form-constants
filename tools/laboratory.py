"""Build the portable, public subset of generated laboratory measurements."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/"reports"/(name+".json")).read_bytes())


def study(family,key,title,source,label,result):
    return dict(model_family=family,source_key=key,title=title,url=source,label=label,
                implementation_status="comparison" if label!="Background" else "context_only",
                public_claim_level="diagnostic",rights_status="citation_and_derived_summary",
                result=result)


def build():
    source = read("coupled-benchmark")
    digest = hashlib.sha256((ROOT/"viewer/coupled-core.js").read_bytes()).hexdigest()
    if digest!=source["core_sha256"]:
        raise ValueError("Recompute the benchmark before changing the simulator")
    selected = [r for r in source["conditions"] if r["dt"]==1 and r["name"] in ("rule","coupled")]
    sweep = {}
    for row in selected:
        sweep.setdefault(row["hz"],{"hz":row["hz"]})[row["name"]]=row["means"]["spatial_sd"]
    if len(sweep)!=12 or any(len(row)!=3 for row in sweep.values()):
        raise ValueError("Incomplete paired sweep")
    if any(row["resolved"] for row in source["contrasts"] if row["name"] in ("rule","coupled")):
        raise ValueError("Reassess the interpretation of the primary test")
    panels = []
    stills = read("figure-targets/bressloff-generated-stills")["stills"]
    refined = read("bressloff-refinement")
    for a,b in zip(stills,refined["panels"],strict=True):
        if a["preset"]["id"]!=b["id"] or a["width"]!=192 or refined["side"]!=192:
            raise ValueError("Incompatible panel identities or resolution")
        bits=np.frombuffer(base64.b64decode(a["image"]["data_base64"]),np.uint8)>0
        if not np.isclose(bits.mean(),b["rust_v3"]["density"]):
            raise ValueError("Stale comparison")
        panels.append(dict(id=b["id"],label=b["retinal_figure"]+" · "+a["rendered_pattern"].replace("_"," ")+
                           " · "+a["rendered_contour_mode"].replace("_"," "),
                           original=base64.b64encode(np.packbits(bits)).decode("ascii"),
                           transfer=b["generated_mask"],before=b["rust_v3"],after=b["refined"]))
    registry = [
        study("rule_flicker_ei","rule_2011","Rule et al. · 2011","https://doi.org/10.1371/journal.pcbi.1002158",
              "Diffuse input","A time-periodic drive can destabilize spatially uniform activity. Measuring wave number in excitatory widths reduces the error against 22 published boundary values."),
        study("bressloff_orientation_hypercolumn","bressloff_2001","Bressloff et al. · 2001","https://doi.org/10.1098/rstb.2000.0769",
              "Spontaneous forms","The atlas compares frequency structure and pixel overlap separately. Narrower contours can improve the first score while lowering the second."),
        study("rule_orientation_reduced_hybrid","hewitt_2026_preprint","Hewitt et al. · 2026 preprint","https://doi.org/10.31234/osf.io/2gtsy_v1",
              "Image recreation","Two experiments provide 763 reconstructions under three conditions. The generative and freehand tasks yield different estimates of fine detail."),
        study("rule_flicker_ei","amaya_2023","Amaya et al. · 2023","https://doi.org/10.1371/journal.pone.0284271",
              "Human ratings","Across twelve conditions, the strongest geometric ratings occur at 10 Hz. An exploratory one-dimensional ring peaks at 18 Hz in a separate matched-duty comparison."),
        study("rule_flicker_ei","pearson_2016","Pearson et al. · 2016","https://doi.org/10.7554/eLife.17072",
              "Motion","The annulus experiment measures motion. The simulated ring has too little directional power for a reliable speed estimate at 10 Hz."),
        study("rule_flicker_ei","gulbinaite_2024","Gulbinaite et al. · 2024","https://pubmed.ncbi.nlm.nih.gov/39255789/",
              "Mouse cortex","The temporal response of a simulated ring shares only one of three reported mouse peaks. Cell spacing has no independent conversion to millimeters."),
        study("nicks_orthogonal_response","nicks_2021","Nicks et al. · 2021","https://doi.org/10.1137/20M1366885",
              "Localized response","The balanced field decays. Changing the tested convolution boundaries alone cannot explain sustained traveling waves under the specified steady drive."),
        study("bolelli_time_periodic_input","bolelli_prandi_2025","Bolelli and Prandi · 2025","https://doi.org/10.1007/s10851-025-01257-7",
              "Periodic forcing","Different initial states yield distinct repeating solutions for the high-gain response. Their existence leaves the question of stability open."),
        study("phenomenology","grove_2026","Grove et al. · 2026 preprint","https://doi.org/10.64898/2026.02.18.705710",
              "Background","A large drawing collection includes crosses and concentric squares. These challenge classifications based only on the classical forms."),
        study("phenomenology","hewitt_2026_6d","Hewitt et al. · 2026","https://doi.org/10.1098/rsos.260647",
              "Background","The six-dimensional questionnaire distinguishes geometry from vividness, detail and other judgments that cannot be read directly from a simulation."),
        study("author_demos","rule_neuralfield","Michael Rule · neuralfield","https://github.com/michaelerule/neuralfield",
              "Background","The author’s browser demonstrations span multiple model variants. They provide a separate interactive reference for the behavior of neural fields.")
    ]
    return dict(format="field-laboratory-v1",model_family=source["model_family"],
                source_key=source["source_key"],implementation_status="experimental",
                public_claim_level="diagnostic",rights_status="original_simulations_and_aggregates",
                calibration_claim_allowed=False,registry=registry,panels=panels,
                sweep=[sweep[hz]for hz in sorted(sweep)],observations=source["observations"],
                finding="The generative tool shows a larger fine-scale share at 11 Hz. For freehand drawings the interval includes zero. Both simulated fields become nearly uniform at 11 Hz, so neither provides a usable prediction of that difference.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path)
    args=cli.parse_args()
    data=(json.dumps(build(),indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode()
    if args.out:
        args.out.write_bytes(data)
    elif data!=(ROOT/"viewer/laboratory.json").read_bytes():
        raise SystemExit("Laboratory data drift")
