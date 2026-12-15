"""Plot X/Y and signed departure from reflection symmetry on the 99-site cell."""
import argparse
import csv
import json
from pathlib import Path


def render(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter

    root=Path(__file__).resolve().parents[1]
    d=json.loads((root/"reports/bressloff-arc-turn99.json").read_bytes())
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    ink="#183143"
    fig,axes=plt.subplots(1,2,figsize=(12,5.9))
    fig.subplots_adjust(left=.095,right=.965,top=.75,bottom=.24,wspace=.31)
    fig.text(.055,.90,"Which fields meet at the turn?",size=22,weight="bold",color=ink)
    fig.text(.055,.84,"Figure 38   /   99 × 99 sites   /   48 orientations   /   Bias 0.01   /   Matched sampling position",size=11,color="#566476")
    def add(key, row):
        records.append([key,row["excess"],row["ratio"],row["signed_mirror"],row.get("de_ds",""),row["residual"]])
    for key in ("branch","return_path","reverse_check"):
        for row in d[key]:
            add(key,row)
    add("matched_return",d["return_field"])
    add("join",d["join"]["field"])
    for ax,key,title,unit in zip(axes,("ratio","signed_mirror"),
                                  ("The ratios nearly coincide","The fields differ in reflection symmetry"),
                                  ("First-wave ratio  X/Y","Signed reflection difference (%)")):
        ax.set_title(title,loc="left",pad=12,color=ink,size=12.5,weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dce4e8")
        ax.tick_params(length=0,pad=7,colors=ink)
        factor=1 if key=="ratio" else 100
        if key=="ratio":
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.5f"))
        else:
            ax.axhline(0,color="#99a9b5",lw=.8)
        ax.set(xlabel="Gain above onset (%)",ylabel=unit,xlim=(9.897,10.006))
        for part,color,label in [("branch","#975332","Restart to corrected reflection"),
                                 ("return_path","#5f50a2","Original return")]:
            group=d[part].copy()
            if part=="return_path":
                group.insert(3,d["return_field"])
            ax.plot([100*r["excess"] for r in group],[factor*r[key] for r in group],".-",lw=1.9,
                    color=color,ms=7,label=label)
        for row in [d["return_field"],d["branch"][11]]:
            ax.scatter(100*row["excess"],factor*row[key],s=45,facecolor="white",edgecolor=ink,zorder=6)
        ax.axvline(100*d["return_field"]["excess"],color=ink,lw=.8,ls="--",alpha=.7)
    axes[0].annotate("9.9239%",(9.9239,.016956),xytext=(9.8985,.01702),
                     arrowprops=dict(arrowstyle="->",color=ink),color=ink)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.5,.072),
               frameon=False,ncol=2,fontsize=10)
    fig.text(.055,.04,"Open circles compare two fields at the same gain. The full-field difference is 0.0942%, even though the ratios nearly agree.",size=10,color="#566476")
    fig.savefig(out/"Figure38-turn99.png",dpi=160)
    plt.close(fig)
    with (out/"Figure38-turn99.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["path","excess_fraction","X_over_Y","signed_mirror_fraction","de_ds","residual"])
        writer.writerows(records)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    render(cli.parse_args().out)
