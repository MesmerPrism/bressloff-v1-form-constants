"""Frozen mask comparison, angle controls and a separate author-version fit."""
import argparse
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
PANELS = ("33b","34b")
SOURCE = ROOT/"reports/bressloff-registration.json"


def frozen():
    panels = json.loads(SOURCE.read_bytes())["panels"]
    masks = {}
    for panel in PANELS:
        row = next(r for r in panels if r["retinal_figure"]==panel)
        data = base64.b64decode(row["generated_mask"],validate=True)
        masks[panel] = np.unpackbits(np.frombuffer(data,np.uint8)).reshape(192,192).astype(float)
    return masks


def compare(ink,masks):
    if ink.shape!=(192,192) or not np.isfinite(ink).all() or np.linalg.norm(ink)==0:
        raise ValueError("Invalid image")
    return {k:float(np.sum(ink*m)/(np.linalg.norm(ink)*np.linalg.norm(m))) for k,m in masks.items()}


def coverage(page,box,zoom):
    import fitz
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),clip=box,colorspace=fitz.csGRAY)
    rect = (box.x0*zoom-pix.x,box.y0*zoom-pix.y,box.x1*zoom-pix.x,box.y1*zoom-pix.y)
    image = Image.frombytes("L",(pix.width,pix.height),pix.samples)
    return 1-np.asarray(image.resize((192,192),Image.Resampling.LANCZOS,box=rect))/255.


def controls(points,angles,params,render):
    return {str(d):render(points,angles+np.deg2rad(d),params["length_at_unit_radius"],
                          params["width_at_unit_radius"],params["center_offset_px"])
            for d in (0,45,90,135)}


def preview(points,angles,length,width,offset=(0.,0.)):
    """Draw generated segments in grayscale without the scoring threshold."""
    image = Image.new("L",(3072,3072))
    draw = ImageDraw.Draw(image)
    radius = np.exp(points[:,0])
    center = 16*(96*(1+1j+radius*np.exp(-1j*points[:,1]))+complex(*offset))
    direction = 8*radius*np.exp(-1j*angles)
    for z,d in zip(center,direction):
        x,y = max(length*abs(d)-.5,0),max(width*abs(d)-.5,0)
        if y<=0:
            # Subpixel strokes still contribute gray coverage near the center.
            a,b = z-x*d/abs(d),z+x*d/abs(d)
            ink = round(255*2*width*abs(d)*min(1.,2*length*abs(d)))
            draw.line([(a.real,a.imag),(b.real,b.imag)],fill=ink)
            continue
        pts = z+(d/abs(d))*np.array([x+1j*y,x-1j*y,-x-1j*y,-x+1j*y])
        draw.polygon([(v.real,v.imag) for v in pts],fill=255)
    stream = BytesIO()
    image.resize((768,768),Image.Resampling.LANCZOS).save(stream,format="PNG")
    return base64.b64encode(stream.getvalue()).decode()


def author_fit(model,page,box,observed):
    import bressloff_registration as reg
    sizes = []
    for path in page.get_drawings():
        for line in path["items"]:
            if line[0]!="l":
                continue
            a,b = line[1:]
            r = abs((a+b)/2-(box.tl+box.br)/2)/(box.width/2)
            if .3<r<.9:
                sizes.append([abs(a-b)/r,path["width"]/r])
    length,width = np.median(sizes,axis=0)*192/box.width
    shift,cost = reg.radial_origin(model,*observed)
    m = reg.render_segments(*reg.sites(model,shift),length,width)
    scores = []
    for zoom in (4,8):
        ink = coverage(page,box,zoom)
        scores.append(dict(zoom=zoom,ink_cosine=compare(ink,{"fit":m})["fit"],
                           **reg.registration_score(m,ink>.5)))
    return dict(log_radius_shift=shift,phase_cost=cost,length=float(length),width=float(width),
                generated_mask=reg.pack(m),scores=scores,
                preview_png=preview(*reg.sites(model,shift),length,width))


def report():
    import fitz
    from bressloff_retinal import AUTHOR, author_boxes, manuscript_panels
    from bressloff_registration import boxes, fixed_models, sites, render_segments
    from stability_targets import SOURCE as journal
    masks = frozen()
    holdout = json.loads((ROOT/"reports/bressloff-holdout.json").read_bytes())["panels"]
    with fitz.open(journal) as doc:
        models = fixed_models(doc,holdout)
    params = json.loads(SOURCE.read_bytes())["panels"][11]["parameters"]
    variants = controls(*sites(models[11][1],params["log_radius_shift"]),params,render_segments)
    if not np.array_equal(variants["0"],masks["34b"]):
        raise ValueError("Could not reproduce frozen 34b")
    even = json.loads(SOURCE.read_bytes())["panels"][9]["parameters"]
    even_png = preview(*sites(models[9][1],even["log_radius_shift"]),even["length_at_unit_radius"],
                       even["width_at_unit_radius"],even["center_offset_px"])
    trials = []
    for version,path,index in (("journal",journal,21),("author",AUTHOR,54)):
        with fitz.open(path) as doc:
            page = doc[index]
            if version=="author":
                bounds = author_boxes(page)
                observations = list(manuscript_panels(doc))[2:]
                fits = {label:author_fit(models[i][1],p,b,obs)
                        for label,i,(_,obs,p,b) in zip(PANELS,(9,11),observations,strict=True)}
            else:
                bounds = [fitz.Rect(b) for b in boxes(page,page.get_drawings(extended=True))[1:4:2]]
            for panel,box in zip(PANELS,bounds,strict=True):
                for zoom in (4,8):
                    ink = coverage(page,box,zoom)
                    trials.append(dict(version=version,panel=panel,zoom=zoom,
                                       scores=compare(ink,masks),axis_controls=compare(ink,variants)))
    return dict(format="bressloff-editions-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="bressloff-2001",implementation_status="frozen generated mask comparison",
                public_claim_level="version-specific diagnostic",calibration_claim_allowed=False,
                rights_status="generated drawings and derived metrics only",metric="ink cosine",author_fit=fits,
                journal_33b_png=even_png,
                mask_hashes={k:hashlib.sha256(np.packbits(v.astype(bool)).tobytes()).hexdigest()
                             for k,v in masks.items()},trials=trials)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_bytes((json.dumps(report(),indent=2,allow_nan=False)+"\n").encode())
