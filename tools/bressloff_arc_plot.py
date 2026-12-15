"""Plot the local turn and the equal-gain solutions from the two arc reports."""
import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COLORS = ("#146c78", "#984422")
STATES = ("lower", "restart", "returned")
LABELS = ("From 6%", "Restart", "After turn")
MARKERS = ("s", "o", "^")


def render(data, grid, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder.mkdir(exist_ok=True, parents=True)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 5.85), gridspec_kw={"width_ratios":[1.45, 1]})
    fig.subplots_adjust(left=.085, right=.97, top=.75, bottom=.24, wspace=.28)
    ink = "#1c2a38"
    fig.text(.055, .895, "Where the second solution turns", size=22, weight="bold", color=ink)
    fig.text(.055, .836, "Figure 38   /   Stationary fields in one periodic cell   /   48 orientations   /   Bias 0.01", size=11, color="#546374")
    for a, title in zip((ax, bx), ("Following the curve in gain", "At exactly 10% above onset")):
        a.set_title(title, fontsize=13, weight="bold", loc="left", pad=12, color=ink)
        a.spines[:].set_visible(False)
        a.grid(axis="y", color="#dce4e8", zorder=0)
        a.set_axisbelow(True)
        a.tick_params(length=0, pad=6, colors=ink)
        a.set_ylabel("First-wave ratio  X/Y", labelpad=9, color=ink)
    records = []
    for part, color in zip(("main", "fine"), COLORS):
        arc, fields = data[part]["arc"], data[part]["equal_gain"]
        n = arc["n"]
        rows = [r for r in arc["rows"] if r["excess"] <= .1]
        if rows[-1]["excess"] < .1:
            rows.append(fields["returned"])
        ax.plot([100*r["excess"] for r in rows], [r["ratio"] for r in rows],
                ".-", color=color, lw=2, ms=7, label=f"{n} × {n}")
        low = min(rows, key=lambda a:a["excess"])
        ax.annotate(f'{100*low["excess"]:.4f}%', (100*low["excess"], low["ratio"]),
                    xytext=(-5, 14), textcoords="offset points", ha="right", color=color, size=10)
        for row in arc["rows"]:
            records.append([n, "arc", row["excess"], row["ratio"], row["de_ds"], row["residual"]])
        for i,k in enumerate(STATES):
            r = fields[k]
            records.append([n, k, .1, r["ratio"], "", r["residual"]])
            bx.scatter(n, r["ratio"], color=color, s=70, marker=MARKERS[i], zorder=4)
            if i:
                ax.scatter(10, r["ratio"], color=color, s=32, marker=MARKERS[i], zorder=4)
    last = grid["grids"][-1]
    if last["lower"]["solved"]:
        r = last["lower"]["field"]
        bx.scatter(last["n"], r["ratio"], color=ink, s=70, marker=MARKERS[0])
        records.append([last["n"], "lower", .1, r["ratio"], "", r["residual"]])
    ax.axvline(9.875, ls="--", lw=1.2, color="#7c8490")
    ax.text(9.878, .01965, "Failed reverse\ntarget 9.875%", fontsize=9, color="#566476")
    ax.set(xlim=(9.869,10.006), ylim=(.0192,.02155), xlabel="Gain above onset (%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.2), ncol=2)
    bx.set(xticks=[81,85,99], xlim=(79,102), ylim=(.012,.022), xlabel="Spatial sites per side")
    bx.text(99, .0167, "Restart and return\nunresolved on 99 × 99", fontsize=9, color="#566476", ha="right")
    bx.legend(handles=[Line2D([], [], color=ink, marker=m, ls="", label=l)
                       for m,l in zip(MARKERS,LABELS)], frameon=False, ncol=3, fontsize=9,
              loc="upper center", bbox_to_anchor=(.5, -.2), columnspacing=.9, handletextpad=.3)
    fig.text(.055,.035,"Points show corrected solutions. Lines join consecutive samples. The limiting shape and stability remain open.",size=10,color="#546374")
    fig.savefig(folder/"Figure38-arc.png", dpi=170)
    plt.close(fig)
    with (folder/"Figure38-arc.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["n","path","excess_fraction","X_over_Y","de_ds","max_residual"])
        writer.writerows(records)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    render(*(json.loads((ROOT/"reports"/f"bressloff-{k}.json").read_bytes())
             for k in ("arc", "arc-grid")), args.out)
