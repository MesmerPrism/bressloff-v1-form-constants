"""Plot and export equal-gain comparisons in the Figure 38 endpoint report."""
import argparse
import csv
import json
from pathlib import Path


def records(data):
    for arm in data["arms"]:
        for row in arm["rows"]:
            fields = {r["n"]:r for r in row["fields"]}
            for delta in row["differences"]:
                a,b = fields[delta["previous_n"]],fields[delta["n"]]
                yield dict(arm=arm["arm"],excess_pct=round(100*row["excess"],4),
                           from_sites=a["n"],to_sites=b["n"],
                           from_ratio=a["ratio"],to_ratio=b["ratio"],
                           from_x=a["x"],to_x=b["x"],
                           from_wave_rms=a["mode_rms"],to_wave_rms=b["mode_rms"],
                           field_error_pct=100*delta["field"],wave_error_pct=100*delta["wave"],
                           projection_error_pct=100*delta["projection"],within=delta["within"])


def export(data,out,alternative):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D

    out.mkdir(parents=True,exist_ok=True)
    table=list(records(data))
    for row in table:
        control=row["arm"]=="small" and row["excess_pct"]==10. and row["to_sites"]==81
        row["alternative_81_site_restart_ratio"]=alternative if control else None
    with (out/"Figure38-endpoint.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    ink="#182e3d"
    gray="#455b6a"
    paper="#faf9f5"
    colors=["#07776e","#be5219","#59429b"]
    styles=["-","--",":"]
    fig,axes=plt.subplots(2,2,figsize=(12,9.3),facecolor=paper)
    fig.subplots_adjust(left=.085,right=.97,top=.809,bottom=.142,hspace=.6,wspace=.25)
    fig.text(.055,.949,"V1   /   FIGURE 38                                    POSITIVE UNEQUAL WAVES",fontsize=10,color=colors[0],weight="bold")
    fig.text(.055,.898,"How sensitive is the first wave to spatial resolution?",color=ink,weight="bold",fontsize=21)
    fig.text(.055,.86,"At each gain the three grids solve the same model with 48 orientations. X/Y measures the first wave relative to the other two.",fontsize=10.4,color=gray)
    for col,arm in enumerate(data["arms"]):
        rows=arm["rows"]
        gain=[r["excess"]*100 for r in rows]
        top,lower=axes[:,col]
        for ax in (top,lower):
            ax.set_facecolor(paper)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y",color="#d6dddb",linewidth=.75)
            ax.tick_params(length=0,pad=6,colors=gray,labelsize=9.5)
            ax.set_xticks(range(6,11),labels=[f"{i}%" for i in range(6,11)])
            ax.set_xlim(5.96,10.04)
            ax.set_xlabel("Gain above onset",fontsize=10,color=gray,labelpad=6)
        top.set_title(("Small first wave" if col==0 else "Large first wave")+"    /    X/Y",loc="left",color=ink,weight="bold",fontsize=12,pad=11)
        lower.set_title("Change from 63 to 81 sites per side",loc="left",color=ink,weight="bold",fontsize=12,pad=11)
        for k,n in enumerate(data["grids"]):
            top.plot(gain,[r["fields"][k]["ratio"] for r in rows],styles[k],lw=2.5,color=colors[k],label=str(n)+" sites")
        if arm["arm"]=="small":
            top.scatter([10.],[alternative],s=43,facecolor=paper,edgecolor=colors[2],lw=2,clip_on=False,zorder=4)
            top.annotate(f"81-site fixed-gain restart   {alternative:.5f}",(10.,alternative),xytext=(-10,-4),
                         textcoords="offset points",ha="right",color=colors[2],fontsize=9.6,
                         bbox=dict(facecolor=paper,edgecolor="none",pad=1.5))
            top.set_ylim(top.get_ylim()[0],alternative*1.07)
        for k,(key,title) in enumerate(zip(("field","wave","projection"),("Full field","Whole wave","Projection X"))):
            values=[100*r["differences"][-1][key] for r in rows]
            lower.plot(gain,values,styles[k],lw=2.4,color=colors[k],label=title)
        lower.set_yscale("log")
        lower.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}%"))
        lower.tick_params(which="minor",length=0)
        lower.grid(axis="y",which="minor",color="#e6ebe8",linewidth=.5)
    for y,ax in ((.481,axes[0,0]),(.066,axes[1,0])):
        labels=ax.get_legend_handles_labels()[1]
        handles=[Line2D([],[],color=c,lw=2.5,ls=ls) for c,ls in zip(colors,styles)]
        fig.legend(handles,labels,ncol=3,loc="center",bbox_to_anchor=(.5,y),frameon=False,fontsize=10,labelcolor=ink,handlelength=3,columnspacing=4)
    fig.text(.5,.019,"Bottom panels use logarithmic scales and different ranges. Each difference is relative to the finer grid. Lines connect sampled gains.",ha="center",color=gray,fontsize=9.3)
    fig.savefig(out/"Figure38-endpoint.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    source=Path(__file__).resolve().parents[1]/"reports/bressloff-endpoint.json"
    control=json.loads(source.with_name("bressloff-beyond.json").read_bytes())
    fixed=next(r for r in control["checks"] if r["n"]==81 and r["arm"]=="small" and r["excess"]==.10)
    export(json.loads(source.read_bytes()),args.out,fixed["ratio"])
