"""Compare roll parity in two distinct versions of Bressloff et al. (2001)."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from bressloff_audit import signed_power
from bressloff_holdout import axial_error, fit_axes, stroke_panels


ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT/"private/papers/bressloff-2001-author-final.pdf"
AUTHOR_URL = "https://www.asc.ohio-state.edu/golubitsky.4/reprintweb-0.5/output/papers/final.pdf"
DOI = "https://doi.org/10.1098/rstb.2000.0769"


def match(first, second):
    """Assign the smaller set in full, ignoring stroke direction and wrapping azimuth."""
    x, a = first
    y, b = second
    cost = cdist(x, y)
    for sign in (-1, 1):
        np.minimum(cost, cdist(x, y+[0, sign*2*np.pi]), out=cost)
    i, j = linear_sum_assignment(cost)
    distances = cost[i, j]
    if not len(i) or distances.max() > .02:
        raise ValueError("Centers differ beyond the holdout registration tolerance")
    return dict(matched_centers=len(i), unmatched_first=len(x)-len(i),
                unmatched_second=len(y)-len(j), max_center_distance=float(distances.max()),
                mean_center_distance=float(distances.mean()),
                mean_axial_difference_deg=axial_error(a[i]-b[j], 1, 0.))


def pixel_vote(image, z, normal):
    """Gradient energy in the transported fourth harmonic of the rendered page."""
    dy, dx = np.gradient(image.astype(float))
    use = (abs(z) >= .15) & (abs(z) <= .90) & ((dx != 0) | (dy != 0))
    if not use.any():
        raise ValueError("Blank annulus")
    g = dx[use] - 1j*dy[use]
    return float(np.average(np.cos(4*(np.angle(g/z[use])-normal)), weights=abs(g)**2))


def rendered_vote(page, box, normal):
    import fitz
    zoom = 8
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=box, colorspace=fitz.csGRAY)
    field = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    y, x = np.ogrid[:pix.height, :pix.width]
    zx = (pix.x+x+.5)/zoom - (box.x0+box.x1)/2
    zy = (box.y0+box.y1)/2 - (pix.y+y+.5)/zoom
    return pixel_vote(field, (zx+1j*zy)/(box.width/2), normal)


def square_clips(page):
    import fitz
    boxes = {tuple(p["scissor"]) for p in page.get_drawings(extended=True)
             if p["type"] == "clip" and 139 < p["scissor"].width < 142
             and abs(p["scissor"].width-p["scissor"].height) < .01}
    return [fitz.Rect(b) for b in sorted(boxes, key=lambda b: (b[0] > 250, b[1]))]


def author_boxes(page):
    """The manuscript puts the b panels in the right column."""
    boxes = square_clips(page)
    if len(boxes) != 4 or boxes[1].x0 > 250 or boxes[2].x0 < 250:
        raise ValueError("Unexpected manuscript layout")
    return boxes[2:]


def author_strokes(page, figure):
    """Read the two tagged right panels in this specific manuscript edition."""
    # Native PDF coordinates are y-up. Check the graphics tags and the simple
    # move/line syntax before relying on the correspondence with the captions.
    blocks = re.findall(rb"/EmbeddedDocument /(\w+) BDC(.*?)EMC", page.read_contents(), re.S)
    if len(blocks) != 4:
        raise ValueError("Unexpected number of embedded drawings")
    for i, (tag, stream) in enumerate(blocks[1::2]):
        key = "Resources/Properties/"+tag.decode()+"/Title"
        title = page.parent.xref_get_key(page.xref, key)[1]
        if title != f"fig{figure+i}R.eps" or re.search(rb"\bcm\b", stream):
            raise ValueError("Unexpected panel or coordinate transform")
        lines = re.findall(rb"([\d.]+)\s+([\d.]+)\s+m\s+([\d.]+)\s+([\d.]+)\s+l", stream)
        if len(lines) < 500 or len(lines) != len(re.findall(rb"\bl\b", stream)):
            raise ValueError("Unsupported manuscript stroke encoding")
        x, y, u, v = np.asarray(lines, float).T
        yield (x+u)/2 + 1j*(y+v)/2, u-x + 1j*(v-y)


def manuscript_panels(doc):
    for i, number in enumerate((21, 23)):
        page = doc[53+i]
        cortical = author_strokes(doc[44+i], number)
        retinal = author_strokes(page, number+10)
        for (_, c), (centers, d), box in zip(cortical, retinal, author_boxes(page), strict=True):
            origin = (box.x0+box.x1)/2 + 1j*(page.rect.height-(box.y0+box.y1)/2)
            z = (centers-origin)/(box.width/2)
            keep = (abs(z) >= .15) & (abs(z) <= .90) & (abs(d) > .3)
            xy = np.column_stack((np.log(abs(z[keep])), np.angle(z[keep])))
            yield np.angle(c), (xy, np.angle(d[keep])), page, box


def journal_panels(doc):
    cortical = [a for p in (16, 17) for _, a in stroke_panels(doc[p], False)]
    for i, number in enumerate((20, 21)):
        page = doc[number]
        boxes = square_clips(page)
        panels = list(stroke_panels(page, True))
        if len(boxes) != len(panels):
            raise ValueError("Unexpected journal layout")
        for j in (1, 3):
            yield cortical[4*i+j], panels[j], page, boxes[j]


def summarize(doc, panels, modes, url):
    summary, samples = {}, {}
    for i, (axis, (xy, angle), page, box) in zip(range(4), panels(doc), strict=True):
        name = f"{31+i}b"
        mode = modes[name]
        k = np.array([mode["kx"], mode["ky"]])/2
        normal = np.arctan2(k[1], k[0])
        order, phase = fit_axes(axis)
        if order != 2:
            raise ValueError("Expected perpendicular cortical axes")
        back = angle-xy[:, 1]
        summary[name] = dict(cortical_panel=f"{21+i}b", cortical_count=len(axis),
                             cortical_axis_deg=float(np.degrees(phase)),
                             count=len(angle), mean_axial_error_deg=axial_error(back, 2, phase),
                             **signed_power(xy, back, k), pixel_vote=rendered_vote(page, box, normal))
        samples[name] = xy, angle
    return dict(url=url, sha256=hashlib.sha256(Path(doc.name).read_bytes()).hexdigest(),
                panels=summary, pair=match(samples["33b"], samples["34b"])), samples


def compare(author, journal):
    import fitz
    reference = json.loads((ROOT/"reports/bressloff-holdout.json").read_bytes())
    modes = {p["retinal_figure"]: p["modes"][0] for p in reference["panels"]}
    with fitz.open(author) as a, fitz.open(journal) as j:
        manuscript, first = summarize(a, manuscript_panels, modes, AUTHOR_URL)
        article, second = summarize(j, journal_panels, modes, DOI)
    return dict(format="bressloff-retinal-v1", model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001", implementation_status="roll comparison across editions",
                public_claim_level="diagnostic", rights_status="summary metrics only",
                calibration_claim_allowed=False, versions=dict(author=manuscript, journal=article),
                cross_version={name: match(first[name], second[name]) for name in first})


def main():
    from stability_targets import SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", type=Path, default=AUTHOR)
    parser.add_argument("--journal", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    data = json.dumps(compare(args.author, args.journal), indent=2, allow_nan=False)
    if args.out:
        args.out.write_bytes((data+"\n").encode())
    else:
        print(data)


if __name__ == "__main__":
    main()
