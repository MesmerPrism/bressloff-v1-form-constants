"""Make original manuscript panels from published project report schemas."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def data(stem):
    root=Path(__file__).resolve().parents[1]
    result=json.loads((root/"reports"/f"bressloff-{stem}.json").read_bytes())
    if result["calibration_claim_allowed"]:
        raise ValueError("Check report scope")
    return result


BLUE="#175879"
RUST="#B84428"


def finish(fig,path):
    for ax in fig.axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#dddddd",lw=.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    fig.savefig(path,metadata={"CreationDate":None,"ModDate":None},bbox_inches="tight")
    plt.close(fig)


def crossings(out):
    study=data("exchange")
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.95),layout="constrained")
    for ax,(kind,title,scale) in zip(axes,[("even","A    Contoured",1e5),("bulk","B    Scalar",1e3)]):
        def match(x):
            return x["kind"]==kind and x["kernel"]=="finite"
        c,=[x for x in study["coefficients"] if match(x) and x["m"] in (1,48)]
        root,=[x for x in study["crossings"] if match(x) and x["n"]==33]
        end=.00086 if kind=="even" else .00055
        r=sorted([x for x in study["rows"] if match(x) and x["n"]==33 and
                  x["bias"]==root["bias"] and x["excess"]<=end]+[root],key=lambda x:x["excess"])
        e=np.linspace(0,end,500)
        b=root["bias"]
        a=c["self_constant"]+b*b*c["self_bias_squared"]
        d=c["gap_constant"]+b*b*c["gap_bias_squared"]
        eta=abs(b*c["eta_per_bias"])
        ax.axhline(0,color="0.35",lw=.75)
        ax.axvline(1e3*root["excess"],ls=":",color=".35",lw=.9)
        ax.axvline(1e3*a*(eta/d)**2,ls="--",color=".35",lw=.9)
        for key,sign,name,color,marker in (("transverse_rate",1,"Larger",BLUE,"o"),
                                            ("paired_rate",-1,"Smaller",RUST,"s")):
            ax.plot(1e3*e,scale*(-d*e/a+sign*eta*np.sqrt(e/a)),color=color,lw=1.4,label=name)
            ax.scatter([1e3*x["excess"] for x in r],[scale*x[key] for x in r],
                       marker=marker,color=color,edgecolor="white",linewidth=.4,zorder=3,s=26)
        ax.set(xlabel=r"Excess gain  $10^3 e$",ylabel=rf"Rate  $10^{int(np.log10(scale))}\lambda$")
        ax.set_title(title,loc="left",weight="bold",fontsize=10)
        ax.legend(frameon=False,loc="upper left" if kind=="even" else "lower left",fontsize=8)
    finish(fig,out/"crossings.pdf")


def aperture(out):
    d=data("aperture")
    rows=d["rows"]
    x=[r["half_width_degrees"] for r in rows]
    root=d["equal_peaks"][-1]
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.85),layout="constrained")
    for ax,quantity,name in zip(axes,["critical_mu","q"],["A    Onset gain","B    Peak wave number"]):
        for p,col,marker in (("even",BLUE,"o"),("odd",RUST,"s")):
            y=[r["parity_branches"][p]["selected_maximum"][quantity] for r in rows]
            ax.scatter(x,y,marker=marker,color=col,label=p.title(),s=23)
            ax.scatter(root["degrees"],root[p+"_q" if quantity=="q" else quantity],
                       marker="x",color="black",s=27,zorder=5)
        ax.set_xticks([0,15,30,45,60,75,90])
        ax.set_xlabel("Aperture half-width (degrees)")
        ax.set_title(name,loc="left",weight="bold",fontsize=10)
        ax.axvline(root["degrees"],color="0.5",linestyle=":",lw=.75)
    axes[0].legend(frameon=False,fontsize=8,loc="lower right")
    finish(fig,out/"aperture.pdf")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
    crossings(args.out)
    aperture(args.out)
