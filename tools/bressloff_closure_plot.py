"""Plot the change in conditional coverage and export measured rates."""
import argparse
import csv
from pathlib import Path
import numpy as np
import bressloff_closure as c


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import LinearTriInterpolator,Triangulation
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Ellipse,Patch
    from matplotlib.colors import ListedColormap
    d=c.w.read("closure")
    old=c.w.read("gaps")
    out.mkdir(exist_ok=True,parents=True)
    with (out/"Figure38-closure.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["case","first_turns","second_turns","first_modes","second_modes",
                         "growth_rate","eigen_residual","finite_difference_residual","rate_error"])
        for r in d["rows"]+d["corners"]:
            boundary="axis" in r
            name="edge_limit" if boundary else "interior"
            shift=[.5,.5] if boundary else [r["i"]/r["d"],r["j"]/r["d"]]
            shape=r["shape"][:2] if boundary else [99,99]
            writer.writerow([name,*shift,*shape,*[r[k] for k in
                             ("rate","eigen_residual","finite_difference_residual","rate_error")]])

    ink,muted,teal,amber,green,blue="#162e41","#435c70","#006558","#f6d5a1","#9ed8ca","#345c8e"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"font.size":11,
        "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted})
    fig,(left,right)=plt.subplots(1,2,figsize=(12,8.2))
    fig.subplots_adjust(left=.085,right=.963,top=.75,bottom=.255,wspace=.23)
    fig.text(.055,.923,"FIGURE 38    /    LINEAR STABILITY OF THE CORRECTED FIELD",color=teal,weight="bold")
    fig.text(.055,.853,"The two estimates meet across the full phase square",size=21,weight="bold")
    fig.text(.055,.802,"Conditional bounds at 99 spatial modes per axis, 48 orientations and 10% above onset.",color=muted)
    left.set_title("Earlier bound   ·   90.13% by area",fontsize=13,weight="bold",pad=12)
    right.set_title("New bound   ·   All nonzero shifts",fontsize=13,weight="bold",pad=12)

    inv=np.linalg.inv(c.BASIS)
    xy,z=c.g.vertices(old["rows"])
    grid=np.linspace(-.5,.5,601)
    i,j=np.meshgrid(grid,grid)
    x,y=i-.5*j,np.sqrt(.75)*j
    k=old["curvature"]["used"]
    tri,_=c.mesh(xy,z,k)
    values=LinearTriInterpolator(Triangulation(*xy.T,triangles=tri.copy()),
                z+.5*k*np.sum(xy**2,axis=1))(x,y)-.5*k*(x*x+y*y)
    left.pcolormesh(i,j,values<0,cmap=ListedColormap([amber,green]),vmin=0,vmax=1,shading="nearest")
    left.scatter(*(xy@inv).T,s=5,color=ink,clip_on=False,zorder=3)

    px,pz=c.nodes(d["rows"])
    r=d["outer"]["radius"]
    for pts,weights,upper,inner in c.pieces(px,pz+d["transfer_allowance"],
                              depth=d["outer"]["depth"],inner=r,far=d["far"]):
        if not np.all((upper<0)|inner):
            raise ValueError("Unresolved region")
        right.add_collection(PolyCollection(pts@inv,facecolors=green,edgecolors="#72b3a5",lw=.36))
    right.add_patch(Ellipse((0,0),2*np.sqrt(2)*r,2*r/np.sqrt(1.5),angle=45,
                            color=blue,zorder=3))
    right.scatter(*(px@inv).T,s=4,color=ink,zorder=2,clip_on=False)
    right.scatter([0],[0],s=24,c="white",edgecolors=ink,lw=.8,zorder=4)
    for ax in [left,right]:
        ax.set(aspect="equal",xlim=(-.5,.5),ylim=(-.5,.5),xticks=[-.5,-.25,0,.25,.5],
               yticks=[-.5,-.25,0,.25,.5],xlabel="First phase advance (turns)")
        for spine in ax.spines.values():
            spine.set_color("#739797")
    left.set_ylabel("Second phase advance (turns)")
    fig.legend(handles=[Patch(color=a,label=b) for a,b in
               [(amber,"Unresolved"),(green,"Finite-wave bound"),(blue,"Long-wave bound")]],
               loc="lower center",bbox_to_anchor=(.5,.123),ncol=3,frameon=False)
    fig.text(.055,.088,"Dots mark interpolation points. At the white center, two uniform translations are neutral under the model assumptions.",color=ink,fontsize=10.6)
    fig.text(.055,.046,"The new result assumes the spectral and numerical error bounds in the report. It applies to a finite Fourier model.",color=muted,fontsize=10.4)
    fig.savefig(out/"Figure38-closure.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
