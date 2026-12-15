"""Visualize conditional interpolation of shifted Figure 38 growth rates."""
import argparse
import csv
from pathlib import Path
import numpy as np
import bressloff_gaps as g


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    from matplotlib.colors import ListedColormap
    d=g.w.read("gaps")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"Figure38-gaps.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["type",*d["rows"][0]])
        writer.writeheader()
        for idx,r in enumerate(d["rows"]):
            writer.writerow(dict(type="interior_limit" if idx<d["edge_limits"] else "interior",**r))
    ink="#152b42"
    gray="#455d70"
    teal="#006B62"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                         "axes.labelcolor":gray,"xtick.color":gray,"ytick.color":gray})
    fig,axes=plt.subplots(1,2,figsize=(12,7.4))
    fig.subplots_adjust(left=.078,right=.966,top=.75,bottom=.22,wspace=.24)
    fig.text(.055,.923,"FIGURE 38    /    STABILITY OF THE CORRECTED PERIODIC FIELD",color=teal,weight="bold")
    fig.text(.055,.85,"How much of the space between tests can we bound?",size=20,weight="bold")
    c=d["curvature"]["used"]
    grid=np.linspace(-.5,.5,801)
    i,j=np.meshgrid(grid,grid)
    x,y=i-.5*j,np.sqrt(.75)*j
    for ax,k,index,title in zip(axes,[d["edge_limits"],len(d["rows"])],[0,2],
                                ["Earlier shifts and edge limits","After 36 additional shifts"]):
        xy,heights=g.vertices(d["rows"][:k])
        z=heights+.5*c*np.sum(xy**2,axis=1)
        hull=g.ConvexHull(np.c_[xy,z])
        tri=hull.simplices[hull.equations[:,2]<-1.e-10].copy()
        surface=LinearTriInterpolator(Triangulation(*xy.T,triangles=tri),z)
        values=surface(x,y)-.5*c*(x*x+y*y)
        ax.pcolormesh(i,j,values<0,cmap=ListedColormap(["#f6d9a8","#9bd6c8"]),vmin=0,vmax=1,
                      shading="nearest",rasterized=True)
        a,b=xy.T
        ax.scatter(a+b/np.sqrt(3),b/np.sqrt(.75),s=7,color=ink,clip_on=False)
        lower=np.floor(1000*d["coverage"][index]["negative"])/10
        ax.set_title(f"{title}  ·  ≥ {lower:.1f}%",pad=13,weight="bold",fontsize=12)
        ax.set(aspect="equal",xlim=(-.5,.5),ylim=(-.5,.5),xticks=[-.5,-.25,0,.25,.5],
               yticks=[-.5,-.25,0,.25,.5],xlabel="First phase advance (turns)")
        for spine in ax.spines.values():
            spine.set_color("#a1b3b9")
    axes[0].set_ylabel("Second phase advance (turns)")
    fig.text(.055,.104,"Green indicates a negative upper estimate. Amber remains unresolved. Dots include the conjugates of measured shifts.",color=ink,fontsize=10.6)
    fig.text(.055,.059,"Area bounds assume the leading rates at the dots are no more than 10⁻⁸ above the estimates. The exact boundary uses a different band.",color=gray,fontsize=10)
    fig.savefig(out/"Figure38-gaps.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
