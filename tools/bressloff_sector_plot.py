"""Plot measured half-lives and export the larger-domain Figure 38 results."""
import argparse
import csv
import json
import math
from pathlib import Path


DIRECTIONS=((1,0),(0,1),(1,1),(2,1),(1,-1))


def records():
    path=Path(__file__).resolve().parents[1]/"reports/bressloff-sectors.json"
    d=json.loads(path.read_bytes())
    rows=[]
    for r in d["rows"]:
        if r["sign"]!="negative" or r["rate"]>=0:
            raise ValueError("A decay-only chart requires resolved negative growth rates")
        rows.append(dict(modes=r["n"],response=r["p"],period=r["d"],i=r["i"],j=r["j"],
                         growth_rate=r["rate"],half_life=-math.log(2.)/r["rate"],
                         eigen_residual=r["eigen_residual"],
                         finite_difference_residual=r["finite_difference_residual"],
                         observed_rate=r["observed_rate"]))
    return rows


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    rows=records()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"Figure38-sectors.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ink,muted,teal,orange="#132E40","#425D6B","#00716B","#B74523"
    plt.rcParams.update({"text.color":ink,"axes.labelcolor":muted,"font.size":11,
                         "xtick.color":muted,"ytick.color":muted,"font.family":"DejaVu Sans"})
    fig=plt.figure(figsize=(13,6.8),facecolor="#F8F9F6")
    fig.text(.055,.923,"FIGURE 38    /    LARGER DOMAINS",fontsize=11,color=teal,weight="bold")
    fig.text(.055,.84,"Longer waves decay more slowly",fontsize=24,weight="bold")
    fig.text(.055,.785,"10% above onset    •    48 orientations    •    Triple response sampling    •    64 distinct cases",fontsize=12,color=muted)
    left,right=fig.add_axes([.117,.287,.344,.362]),fig.add_axes([.60,.287,.348,.362])
    for ax in (left,right):
        ax.set_frame_on(False)
        ax.tick_params(which="both",length=0,pad=7)
        ax.set_axisbelow(True)
    left.set_title("Time to halve the amplitude",loc="left",pad=16,weight="bold")
    left.grid(axis="y",color="#CBD7D5")
    left.set_yscale("log")
    left.set_yticks([100,1000,10000,100000,1000000])
    left.yaxis.set_major_formatter(FuncFormatter(lambda n,_:f"{n:,.0f}"))
    periods=[2,3,4,8,32,128]
    for k,d in enumerate(periods):
        vs=[r["half_life"] for r in rows if r["period"]==d and r["modes"]==135]
        c=teal if d<=4 else orange
        left.vlines(k,min(vs),max(vs),lw=3,color=c)
        left.scatter([k]*len(vs),vs,s=35,color=c,edgecolor="#F8F9F6",zorder=3)
    left.axvline(2.5,ls="--",color="#9EAEAF",lw=1)
    left.set(xlim=(-.48,5.48),ylim=(100,1.8e6),xticks=range(6),xticklabels=periods,
             xlabel="Cells per side",ylabel="Model time units")
    left.text(.24,.91,"All directions",transform=left.transAxes,ha="center",color=teal,weight="bold",fontsize=10)
    left.text(.74,.08,"Five directions",transform=left.transAxes,ha="center",color=orange,weight="bold",fontsize=10)

    right.set_title("Decay at 128 cells per side",loc="left",pad=16,weight="bold")
    right.grid(axis="x",color="#CBD7D5")
    for n,marker,color,offset in [(99,"o",orange,-.19),(135,"s",ink,0),(171,"D",teal,.19)]:
        rates={(r["i"],r["j"]):-1.e6*r["growth_rate"] for r in rows
               if r["period"]==128 and r["modes"]==n}
        right.scatter([rates[k] for k in DIRECTIONS],[i+offset for i in range(5)],
                      color=color,marker=marker,label=f"{n} modes",s=39)
    right.set(yticks=range(5),yticklabels=["(1, 0)","(0, 1)","(1, 1)","(2, 1)","(1, −1)"],
              ylim=(4.53,-.52),xlabel="Decay rate × 1,000,000")
    right.legend(loc="lower center",bbox_to_anchor=(.50,-.43),ncol=3,frameon=False,
                 handletextpad=.2,columnspacing=.85,fontsize=10)
    fig.text(.055,.102,"Left    Each point represents a leading mode at 135 spatial modes per side. The lines show the range across directions.",color=muted)
    fig.text(.055,.058,"Right    The index pair gives the phase shift in units of 1/128 of a turn. Larger rates mean faster decay.",color=muted)
    fig.savefig(out/"Figure38-sectors.png",dpi=140)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
