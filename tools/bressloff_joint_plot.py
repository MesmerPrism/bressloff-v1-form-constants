"""Compare the weak-wave and field changes using the archived joint report."""
import argparse
from pathlib import Path
import numpy as np
from bressloff_joint import w


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    r=w.read("joint")
    old=w.read("continuum")
    native,=[p for p in old["comparisons"] if (p["coarse"],p["fine"])==(207,225)]
    f=[native["field_change"],r["spatial_field"]["field"]]
    rates=[r["native_spatial_rate"],r["spatial_rate"]]
    x=np.array([v["relative"] for v in rates])
    error=np.abs(np.array([v["interval"] for v in rates]).T-x)
    cut=r["rate_benchmark"]
    ink,grey,green,orange="#162e41","#435c70","#00786e","#b94624"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":11,
                         "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":ink})
    fig,ax=plt.subplots(figsize=(11.8,5.1))
    fig.subplots_adjust(left=.245,right=.934,top=.72,bottom=.29)
    fig.text(.055,.907,"FIGURE 38    /    JOINT SPATIAL AND ANGULAR REFINEMENT",color=green,weight="bold")
    fig.text(.055,.795,"How much changes from 207 to 225 modes per axis?",size=20,weight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dfebef")
    ax.set_yticks([1,0],["96 aperture nodes","1,930 → 2,101 nodes"])
    ax.tick_params(length=0,pad=9)
    ax.set_ylim(-.45,1.56)
    ax.set_xlim(0,max(.0016,1.32*max(x+error[1])))
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=2))
    ax.set_xticks(np.arange(0,ax.get_xlim()[1],.0002))
    ax.axvline(cut,ls="--",color=grey,lw=1.5)
    ax.annotate("0.1% benchmark",(cut,1.43),xytext=(-6,0),textcoords="offset points",
                ha="right",va="center",color=grey,fontsize=10)
    for i,y in enumerate([1,0]):
        ax.plot([f[i],x[i]],[y,y],color="#b7cbd4",lw=2,zorder=1)
        ax.scatter(f[i],y,color=green,marker="D",s=62,zorder=3)
        ax.errorbar(x[i],y,xerr=error[:,i:i+1],fmt="o",color=orange,capsize=6,
                    lw=2,ms=8,zorder=3)
        ax.annotate(f"Field   {f[i]:.5%}",(f[i],y),xytext=(0,-23),textcoords="offset points",
                    ha="center",color=green,weight="bold",fontsize=10)
        ax.annotate(f"Rate   {x[i]:.5%}",(x[i]+error[1,i],y),xytext=(9,0),textcoords="offset points",
                    va="center",color=orange,weight="bold",fontsize=10)
    for border in ax.spines.values():
        border.set_visible(False)
    fig.text(.055,.137,"Both fields were solved again at the wider aperture orders. The rate tracks one disturbance at 26.45° and 1/128 of the critical wave number.",fontsize=9.6)
    fig.text(.055,.069,"Whiskers show conditional sensitivity to eigenpair residuals. The field and rate use separate 0.1% tests. Neither bounds the continuum error.",color=grey,fontsize=9.6)
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    plot(cli.parse_args().out)
