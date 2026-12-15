"""Plot the Figure 38 fixed-band comparison using the archived reports."""
import argparse
import csv
import json
from pathlib import Path


def records():
    def read(stem):
        return json.loads((Path(__file__).resolve().parents[1]/"reports"/
                           f"bressloff-{stem}.json").read_bytes())

    native, data, refined = map(read, ("arc-stability", "oversample", "oversample-stability"))
    common = dict(n=data["n"], excess=data["excess"])
    if any(r["excess"] != .10 or r["m"] != 48 for r in (native, data, refined)):
        raise ValueError("Check gain and angle sampling")
    result = []
    for i, p in enumerate(data["grids"]):
        error = max(s[i]["off_grid_defect"] for s in data["fixed"].values())
        result.append(dict(**common, p=p, field="all five original fields", max_translation_error=error))
    rates = {r["name"]: r["even"]["leading_rate"] for r in native["rows"] if r["n"] == data["n"]}
    for name in data["fixed"]:
        result.append(dict(**common, p=data["n"], field=name, even_rate=rates[name]))
    last, = [r for r in refined["rows"] if r["p"] == 396 and r["name"] == "restart"]
    if last["n"] != data["n"] or last["even"]["sign"] != "negative":
        raise ValueError("Check the corrected comparison")
    result.append(dict(**common, p=last["p"], field="corrected restart", even_rate=last["even"]["rate"]))
    return result


def export(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = records()
    out.mkdir(parents=True, exist_ok=True)
    with (out/"Figure38-oversampling.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["n","excess","p","field","max_translation_error","even_rate"])
        writer.writeheader()
        writer.writerows(rows)

    ink, muted, teal, red = "#132E40", "#425D6B", "#00716B", "#B74523"
    plt.rcParams.update({"text.color":ink, "axes.labelcolor":muted, "font.size":11,
                         "xtick.color":muted, "ytick.color":muted, "font.family":"DejaVu Sans"})
    fig = plt.figure(figsize=(13, 6.7), facecolor="#F8F9F6")
    fig.text(.055,.923,"FIGURE 38    /    RESPONSE SAMPLING",fontsize=11,color=teal,weight="bold")
    fig.text(.055,.844,"Five starting fields converge to the same pattern",fontsize=23,weight="bold")
    fig.text(.055,.788,"One periodic cell   •   10% above onset   •   99 × 99 retained spatial modes   •   48 orientations",
             fontsize=12,color=muted)
    left, right = fig.add_axes([.095,.277,.34,.391]), fig.add_axes([.625,.277,.32,.391])
    for ax in (left,right):
        ax.set_frame_on(False)
        ax.tick_params(length=0,pad=8)
    left.set_title("Error after shifting the field",loc="left",pad=16,weight="bold")
    x = [r["p"] for r in rows[:5]]
    y = [r["max_translation_error"] for r in rows[:5]]
    left.semilogy(x,y,"o-",color=teal,linewidth=2.3,markersize=7)
    left.set(xticks=x, ylim=(1.e-14,.1), yticks=[10.**(-i) for i in range(2,15,3)],
             xlabel="Response samples per side")
    left.grid(axis="y",color="#D2DDD9")
    left.set_axisbelow(True)
    left.annotate("0.00352",(x[0],y[0]),xytext=(24,0),textcoords="offset points",color=teal,weight="bold")
    left.annotate("6.35 × 10⁻¹⁴",(x[-1],y[-1]),xytext=(-14,1),ha="right",textcoords="offset points",color=teal,weight="bold")
    right.set_title("Growth of symmetric disturbances",loc="left",pad=16,weight="bold")
    right.axvline(0,color=muted,linewidth=1)
    right.axhline(4.5,color="#BDCECB",linestyle="--",linewidth=1)
    for i,r in enumerate(rows[5:]):
        v = 1000*r["even_rate"]
        color = red if v > 0 else teal
        right.barh(i,v,height=.48,color=color)
        right.text(v+(.09 if v>0 else -.09),i,f"{v:+.2f}",ha="left" if v>0 else "right",
                   va="center",color=color,fontsize=10,weight="bold")
    right.set(yticks=range(6), yticklabels=[r["field"].capitalize() for r in rows[5:10]]+["Corrected"],
              xlim=(-2.8,2.4),ylim=(5.6,-.6),xticks=[-2,-1,0,1,2],xlabel="Leading inversion-even rate × 1,000")
    fig.text(.055,.117,"Left   Maximum shift error across the five original fields. Lower values mean less dependence on grid position.",color=muted)
    fig.text(.055,.072,"Right   Original sampling (99) versus the corrected restart (396). Positive rates grow. The spatial cutoff still matters.",color=muted)
    fig.savefig(out/"Figure38-oversampling.png",dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    export(cli.parse_args().out)
