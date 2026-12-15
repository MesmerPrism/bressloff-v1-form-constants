"""Visualize sampled small-wave states and their one-cell stability."""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
KEYS = ("lower", "restart", "returned", "direct", "mirror")
LABELS = ("From 6%", "Restart", "Return", "Direct", "Mirror")
COLORS = ("#1e6b83", "#aa4724", "#7458a3", "#293b43", "#358353")


def read(stem):
    return json.loads((ROOT/"reports"/f"bressloff-arc-{stem}.json").read_bytes())


def rows():
    ref = read("refinement")
    stability = read("stability")
    start = json.loads((ROOT/"reports/bressloff-arc.json").read_bytes())["main"]["equal_gain"]
    mirrors = {r["n"]:r["field"] for r in read("mirror")["rows"]}
    for row in [dict(n=81, **{k:dict(field=start[k]) for k in KEYS[:3]}),
                *sorted(ref["four"]+ref["shifted"], key=lambda r:r["n"])]:
        n = row["n"]
        route = "arc" if n<=85 else "shifted" if n%4==3 else "four"
        for k in KEYS:
            if (k=="direct" and n!=99) or (k=="mirror" and n not in mirrors):
                continue
            name = k if k in ("mirror","direct") else route
            obs = ref["direct_99"] if k=="direct" else mirrors[n] if k=="mirror" else row[k]["field"]
            match = [r for r in stability["rows"] if r["n"]==n and r["route"]==name and r["name"]==k]
            if len(match)>1 or (n==99 and not match):
                raise ValueError(f"Unexpected rate coverage for {n} {name} {k}")
            rate = match[0] if match else None
            yield dict(n=n, name=k, route=name, ratio=obs["ratio"], mode_rms=obs["mode_rms"],
                       residual=obs["residual"], full_rate=rate["leading_rate"] if rate else None,
                       even_rate=rate["even"]["leading_rate"] if rate else None)


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    records = list(rows())
    out.mkdir(exist_ok=True, parents=True)
    with (out/"Figure38-refinement.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    ink="#1e303c"
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12,6.1),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(left=.085,right=.97,top=.75,bottom=.245,wspace=.31)
    fig.text(.055,.898,"Five stationary solutions on the 99 × 99 grid",size=22,weight="bold",color=ink)
    fig.text(.055,.835,"Figure 38   /   10% above onset   /   One periodic cell   /   48 orientations   /   Bias 0.01",size=11,color="#566476")
    for a,title in zip((ax,bx),("First-wave ratios across grids","Growth of small perturbations at 99 sites")):
        a.set_title(title,loc="left",pad=12,color=ink,size=12.5,weight="bold")
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis="y",color="#dce4e8")
        a.tick_params(length=0,pad=7,colors=ink)
    for i,(k,color,label) in enumerate(zip(KEYS,COLORS,LABELS)):
        data=[r for r in records if r["name"]==k]
        if i<3:
            ax.plot([d["n"] for d in data],[d["ratio"] for d in data],color=color,lw=1.6)
        for d in data:
            ax.scatter(d["n"],d["ratio"],marker=("s","o","^","D","P")[i],s=28,
                       facecolor="white" if d["route"]=="shifted" else color,edgecolor=color,lw=1.6,zorder=4)
        r=data[-1]
        bx.bar(i-.18,1000*r["full_rate"],width=.34,color="#274e67")
        bx.bar(i+.18,1000*r["even_rate"],width=.34,color="#ce7b42")
    ax.set(xlabel="Spatial sites per side",ylabel="First-wave ratio  X/Y",xticks=[81,*range(85,100,2)],xlim=(80,100))
    ax.legend(handles=[Line2D([],[],marker=m,ls="",color=c,label=l) for m,c,l in zip("so^DP",COLORS,LABELS)],
              loc="upper center",bbox_to_anchor=(.5,-.2),ncol=5,frameon=False,fontsize=9,columnspacing=.75,handletextpad=.2)
    bx.axhline(0,color=ink,lw=.9)
    bx.set(xticks=range(5),xticklabels=LABELS,ylabel="Leading growth rate  (× 10⁻³)")
    bx.tick_params(axis="x", labelsize=9)
    bx.legend(labels=["All perturbations","Inversion-even"],handles=[bx.containers[0],bx.containers[1]],
              frameon=False,loc="upper center",bbox_to_anchor=(.5,-.2),ncol=2,fontsize=9)
    fig.text(.055,.048,"Open symbols use a half-cell shift in the starting field. Positive rates indicate instability on the sampled cell.",size=10,color="#566476")
    fig.savefig(out/"Figure38-refinement.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    render(cli.parse_args().out)
