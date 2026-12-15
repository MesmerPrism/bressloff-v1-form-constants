"""Condition summaries and exploratory comparison with finite-time growth rates."""
import argparse
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
# From 05_experiment2_analysis.ipynb in OSF project 2np9g, laboratory light trials.
HZ = (2.5, 5, 8, 11, 16, 24, 40, 80)
DIMS = ("geometric","semantic","detail","vividness","entropy","focality")


def aggregate(rows):
    groups=defaultdict(dict)
    for row in rows:
        code=row["condition"]
        if code in ("A","B","C"):
            continue
        if code not in map(str,range(len(HZ))) or code in groups[row["pcode"]]:
            raise ValueError("Unexpected or duplicate condition")
        groups[row["pcode"]][code]=[float(row[d]) for d in DIMS]
    if len(groups)<2 or any(len(group)!=len(HZ) for group in groups.values()):
        raise ValueError("Unbalanced sample")
    matrix=np.array([[g[str(i)] for i in range(len(HZ))] for g in groups.values()])
    if not np.all((matrix>=1)&(matrix<=5)):
        raise ValueError("Unexpected rating scale")
    results={}
    for j,key in enumerate(DIMS):
        x=matrix[:,:,j]
        delta=x[:,3]-x[:,6]
        means=np.random.default_rng(20261212).choice(delta,(10000,len(delta))).mean(1)
        results[key]=dict(n=len(x),means=x.mean(0).tolist(),sem=(x.std(0,ddof=1)/np.sqrt(len(x))).tolist(),
                          difference_11_40=delta.mean(), paired_ci95=np.quantile(means,[.025,.975]).tolist())
    return results


def report(folder):
    samples={}
    for name,file,count in [("included","df_vhq_lab_dims_excluded.csv",51),
                            ("all","df_vhq_lab_dims.csv",55)]:
        path=folder/file
        with path.open(encoding="utf-8-sig",newline="") as stream:
            metrics=aggregate(csv.DictReader(stream))
        if metrics["geometric"]["n"]!=count:
            raise ValueError("Unexpected dataset release")
        samples[name]=dict(metrics=metrics,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    growth=json.loads((ROOT/"reports/coupled-growth.json").read_bytes())["checks"]
    predictions={}
    for model in ["rule","coupled"]:
        rates=[max((r for r in growth if r["frequency_hz"]==hz),
                   key=lambda r:r["steps_per_period"])[model]["rate_per_s"] for hz in HZ]
        predictions[model]=dict(rate_per_s=rates,peak_hz=HZ[np.argmax(rates)],
            rank_correlations={key:float(spearmanr(rates,samples["included"]["metrics"][key]["means"]).statistic)
                               for key in ("geometric","detail")})
    return dict(format="vhq-growth-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="hewitt_2026_osf_2np9g",implementation_status="post_hoc_frequency_check",
                public_claim_level="diagnostic",rights_status="group_statistics_only",
                calibration_claim_allowed=False,frequencies_hz=HZ,samples=samples,predictions=predictions)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=ROOT/"private/empirical")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.write_text(json.dumps(report(args.folder),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
