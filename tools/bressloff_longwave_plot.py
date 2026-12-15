"""Directional decay and translation symmetry in the corrected Figure 38 field."""
import argparse
import csv
from pathlib import Path
import numpy as np
import bressloff_longwave as w


def rows(report):
    result=[]
    def add(kind,r,m,length):
        if not (r["rate"]<0 and r["predicted"]<0):
            raise ValueError("A decay chart needs negative rates")
        result.append(dict(kind=kind,n=r["n"],m=m,d=r.get("d",""),i=r.get("i",""),j=r.get("j",""),
                           degrees=r["degrees"],length_squared=length,rate=r["rate"],
                           predicted=r["predicted"],relative_error=r["relative_error"],
                           decay_per_squared_shift=-r["rate"]/length,
                           predicted_decay_per_squared_shift=-r["predicted"]/length))
    for r in report["comparisons"]:
        add("sector",r,48,r["length_squared"])
    for model in report["models"]:
        add("peak",model["peak"],48,1/128**2)
        add("reflected",model["reflected"],48,1/128**2)
        for r in model.get("orientation_checks",[]):
            add("orientation",r,r["m"],1/128**2)
        for r in model.get("longer",[]):
            add("longer",r,48,1/r["scale"]**2)
    return result


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    report=w.read("longwave")
    data=rows(report)
    shifts=w.read("translations")["fixed"]
    out.mkdir(parents=True,exist_ok=True)
    with (out/"Figure38-longwave.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

    ink="#182d42"
    teal="#007669"
    coral="#b74825"
    grey="#516678"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":grey,"xtick.color":grey,"ytick.color":grey})
    fig,(a,b)=plt.subplots(1,2,figsize=(13.6,6.6),gridspec_kw={"width_ratios":[1.68,1]})
    fig.subplots_adjust(left=.075,right=.965,top=.72,bottom=.22,wspace=.27)
    fig.text(.055,.923,"FIGURE 38    /    LINEAR STABILITY AT 10% ABOVE ONSET",color=teal,weight="bold")
    fig.text(.055,.848,"Long waves decay slowly. Uniform shifts approach neutrality.",size=21,weight="bold")
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color="#dce4e8")
        ax.set_axisbelow(True)
    a.set_title("Decay per squared wave number  × 1,000",loc="left",weight="bold",pad=16)
    angles=np.linspace(-90,90,1001)
    for model,color,style in zip(report["models"],(coral,teal),("--","-")):
        n=model["n"]
        curve=-1000*w.rates(np.array(model["pencil"]),angles)[:,0]
        a.plot(angles,curve,style,color=color,lw=2,label=f"{n} modes")
        points=[r for r in data if r["n"]==n and r["d"]==128]
        a.scatter([r["degrees"] for r in points],[1000*r["decay_per_squared_shift"] for r in points],
                  s=38 if n==99 else 14,c=color,zorder=4,clip_on=False)
    peak=report["models"][-1]["peak"]
    x=peak["degrees"]
    y=-1000*128**2*peak["rate"]
    reflection=report["models"][-1]["reflected"]
    a.scatter([x,-x],[y,-1000*128**2*reflection["rate"]],s=85,marker="D",edgecolors="white",c=ink,zorder=5)
    a.annotate(f"Weakest predicted decay\nDirect test at {x:.2f}°",(x,y),xytext=(27,20),
               arrowprops=dict(arrowstyle="->",color=ink),ha="center",fontsize=10)
    a.set(xlim=(-90,90),ylim=(0,40),xticks=np.arange(-90,91,30),yticks=np.arange(0,41,10),
          xlabel="Spatial direction of the disturbance")
    a.xaxis.set_major_formatter(FormatStrFormatter("%.0f°"))
    a.legend(loc="upper center",frameon=False,ncol=2,fontsize=10)

    b.set_title("Error after shifting a fixed pattern",loc="left",weight="bold",pad=16)
    for key,label,color in [("half_y","Half a grid step",coral),("grid","Whole steps",teal)]:
        vals=[r["shifts"][key]["commutator_max"] for r in shifts]
        b.semilogy(range(len(shifts)),vals,"o-",color=color,label=label,lw=2,ms=6)
    b.set(ylim=(2.e-16,1.e-6),xticks=range(len(shifts)),xticklabels=[f'{r["p"]:,}' for r in shifts],
          yticks=[10.**k for k in range(-15,-6,2)],xlabel="Response samples per axis")
    b.legend(loc="upper right",frameon=False,fontsize=10)
    fig.text(.055,.092,"Curves show the quadratic estimate. Dots show tests on 128 × 128 repeats. Diamonds mark free wave vectors at 135 modes.",color=grey)
    fig.text(.055,.052,"The shift test holds the 99-mode field fixed and compares translating before and after evaluating the equation. Both panels use 48 orientations.",color=grey,fontsize=10)
    fig.savefig(out/"Figure38-longwave.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
