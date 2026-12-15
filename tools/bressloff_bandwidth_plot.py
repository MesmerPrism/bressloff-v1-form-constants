"""Reproduce the Figure 38 resolution chart and numeric comparisons."""
import argparse
import csv
import json
from pathlib import Path


def load(stem):
    return json.loads((Path(__file__).resolve().parents[1]/"reports"/f"bressloff-{stem}.json").read_bytes())


def comparisons():
    old, study = load("oversample"), load("bandwidth")
    if old["excess"] != study["excess"] or study["limits"]["field"] != .001:
        raise ValueError("Check gain and reference limits")
    rows = {r["key"]:r for r in study["rows"]}
    last = study["extension"]
    rows[last["key"]] = last
    records = []

    def add(group, a, c, change):
        records.append(dict(group=group,previous_n=a["n"],n=c["n"],previous_m=a["m"],m=c["m"],
                            previous_p=a["p"],p=c["p"],aperture_nodes=c["aperture_nodes"],
                            ratio=c["field"]["ratio"],field_percent=100*change["field"],
                            wave_percent=100*change["wave"],projection_percent=100*change["projection"],
                            passed_field=change["field"]<=study["limits"]["field"],
                            passed_all=change["within"]))

    first, = [r for r in old["cutoff"] if r["n"]==85]
    add("adjacent",dict(first,m=old["m"]),rows["restart-297"],first["change"])
    for key in ("cutoff-117","n135-m48-p405","n153-m48-p459",last["key"]):
        r=rows[key]
        add("adjacent",rows[r["source"]],r,r["change"])
    for r in study["wider_steps"]:
        add("wider",rows[r["source"]],rows[r["target"]],r["change"])
    add("wider",rows[last["wide_source"]],last,last["wide_change"])
    for key in ("n99-m72-p297","n99-m96-p297","n135-m72-p405"):
        r=rows[key]
        add("orientations",rows[r["source"]],r,r["change"])
    for r in study["locked_angles"]:
        add("fixed wavelength",rows[r["source"]],rows[r["target"]],r["change"])
    return records


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=comparisons()
    out.mkdir(exist_ok=True,parents=True)
    with (out/"Figure38-bandwidth.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ink,muted,teal,orange="#132E40","#425D6B","#00716B","#B74523"
    plt.rcParams.update({"text.color":ink,"axes.labelcolor":muted,"font.size":11,
                         "xtick.color":muted,"ytick.color":muted,"font.family":"DejaVu Sans"})
    fig=plt.figure(figsize=(13,6.6),facecolor="#F8F9F6")
    fig.text(.055,.923,"FIGURE 38    /    SPATIAL RESOLUTION",fontsize=11,color=teal,weight="bold")
    fig.text(.055,.837,"How much does the field change on a finer grid?",fontsize=23,weight="bold")
    fig.text(.055,.779,"One periodic cell   •   10% above onset   •   48 orientations   •   Triple response sampling on each axis",
             fontsize=12,color=muted)
    left,right=fig.add_axes([.102,.282,.366,.377]),fig.add_axes([.58,.282,.365,.377])
    for ax in (left,right):
        ax.set_frame_on(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color="#CBD7D5")
        ax.set_axisbelow(True)
    left.set_title("Relative change in the full field",loc="left",pad=16,weight="bold")
    left.axhline(.1,ls="--",color=ink,lw=1.5)
    y=[r["field_percent"] for r in rows[:8]]
    left.bar(range(8),y,color=[teal if v<=.1 else orange for v in y],width=.66)
    for i,v in enumerate(y):
        left.text(i,v+.004,f"{v:.3f}",ha="center",fontsize=9,color=ink)
    left.set(ylim=(0,.18),yticks=[0,.05,.1,.15],yticklabels=["0","0.05%","0.10%","0.15%"],
             xticks=range(8),xticklabels=[f'{r["previous_n"]}\n↓\n{r["n"]}' for r in rows[:8]])
    left.axvline(4.5,ls=":",color=muted)
    left.text(2,-.051,"Adjacent grids",ha="center",color=muted)
    left.text(6,-.051,"Wider steps",ha="center",color=muted)
    right.set_title("First-wave amplitude ratio",loc="left",pad=16,weight="bold")
    first,=[r for r in load("oversample")["cutoff"] if r["n"]==85]
    x=[85]+[r["n"] for r in rows[:5]]
    ratio=[first["field"]["ratio"]]+[r["ratio"] for r in rows[:5]]
    right.plot(x,ratio,"o-",color=teal,lw=2.2,ms=7)
    right.set(xticks=x,yticks=[.0172,.0173,.0174,.0175],ylim=(.01717,.01752),
              xlabel="Retained spatial modes per side")
    for i in [0,1,-1]:
        right.annotate(f"{ratio[i]:.6f}",(x[i],ratio[i]),xytext=(0,-21 if i==1 else 12),
                       ha="right" if i==-1 else "left" if i==0 else "center",
                       textcoords="offset points",color=teal,weight="bold",fontsize=10)
    fig.text(.055,.102,"The dashed line marks the 0.1% field tolerance. Each pair compares the complete pattern on the finer grid.",color=muted)
    worst=max(r["field_percent"] for r in rows[8:])
    fig.text(.055,.058,f"Across six separate comparisons of orientation counts, the largest field change was about {worst:.5f}%.",color=muted)
    fig.savefig(out/"Figure38-bandwidth.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
