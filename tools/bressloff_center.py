"""Evaluate the center prediction on generated geometry and two archived tasks."""
import argparse
import base64
from collections import defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from recreations import CODES, ROOT, TRIAL


FREQUENCIES = (11,40,80)
PROTOCOL = ROOT/"docs/BRESSLOFF_CENTER_PROTOCOL.md"
OFFSETS = (.30,.15,.45)
NAMES = ("primary","near","far","smooth","random")
SEED = 20261212
Y,X = np.mgrid[-1:1:192j,-1:1:192j]
MASK = (np.hypot(X,Y)>=.15)&(np.hypot(X,Y)<=.9)
Z = (X+1j*Y)[MASK]


@lru_cache(None)
def bearings(offset):
    origins = np.r_[0.,offset*np.exp(1j*np.pi*np.arange(8)/4)]
    p = np.exp(-2j*np.angle(Z[None,:]-origins[:,None]))
    return p,p*p


def score(u,offset=.30,sigma=1.):
    if u.shape!=(192,192) or not np.isfinite(u).all():
        raise ValueError("Expected finite 192-pixel image")
    dy,dx = np.gradient(gaussian_filter(u.astype(float),sigma))
    g = (dx+1j*dy)[MASK]
    energy = abs(g)**2
    if energy.mean()<=1.e-14:
        return dict(center=0.,displaced=0.,advantage=0.,flat=True)
    b2,b4 = bearings(offset)
    moment = g*g
    fourth = np.divide(moment*moment,energy,out=np.zeros_like(g),where=energy>0)
    strengths = np.maximum(abs(b2@moment),abs(b4@fourth))/energy.sum()
    at,away = float(strengths[0]),float(strengths[1:].mean())
    return dict(center=at,displaced=away,advantage=at-away,flat=False)


def scramble(u,seed):
    noise = np.random.default_rng(seed).standard_normal(u.shape)
    phase = np.angle(np.fft.fft2(noise))
    phase[0,0] = 0.
    return np.fft.ifft2(abs(np.fft.fft2(u))*np.exp(1j*phase)).real


def measure(u,seed):
    scores = [score(u,o) for o in OFFSETS]+[score(u,sigma=2.),score(scramble(u,seed))]
    metrics = {k:v["advantage"] for k,v in zip(NAMES,scores,strict=True)}
    return dict(metrics,center=scores[0]["center"],displaced=scores[0]["displaced"],
                flat=scores[0]["flat"],adjusted=metrics["primary"]-metrics["random"])


def interval(x):
    x = np.asarray(x,dtype=float)
    if x.ndim!=1 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Need at least two participants")
    samples = np.random.default_rng(SEED).choice(x,(10000,len(x)))
    return dict(n=len(x),mean=float(x.mean()),ci95=np.quantile(samples.mean(1),[.025,.975]).tolist())


def agrees(mean,bounds):
    return bool(mean>0. and len(bounds)==4 and all(lo>0 for lo,_ in bounds))


def forward():
    reference = json.loads((ROOT/"reports/bressloff-registration.json").read_bytes())
    rows = []
    for i,r in enumerate(reference["panels"]):
        raw = base64.b64decode(r["independent_mask"],validate=True)
        im = np.unpackbits(np.frombuffer(raw,np.uint8)).reshape(192,192)
        rows.append(dict(panel=r["retinal_figure"],**measure(im,SEED+i)))
    if len(rows)!=16:
        raise ValueError("Incomplete fixed panel set")
    means = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!="panel"}
    return dict(protocol_sha256=hashlib.sha256(PROTOCOL.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                panels=rows,means=means)


def summarize(people):
    ordered = [people[p] for p in sorted(people)]
    for person in ordered:
        if [len(person[f]) for f in FREQUENCIES]!=[3,3,1]:
            raise ValueError("Missing or repeated images")
    def averages(key,frequencies,nonflat=False):
        result = []
        for person in ordered:
            trials = [[r[key] for r in person[f] if not nonflat or not r["flat"]] for f in frequencies]
            if all(trials):
                result.append(float(np.mean([np.mean(t) for t in trials])))
        return interval(result)
    pooled = {k:averages(k,(11,40)) for k in (*NAMES,"center","displaced","adjusted")}
    pooled["nonflat"] = averages("primary",(11,40),True)
    by_hz = [dict(hz=f,primary=averages("primary",(f,)),adjusted=averages("adjusted",(f,)),
                  flat=sum(t["flat"] for p in ordered for t in p[f])) for f in FREQUENCIES]
    return dict(participants=len(people),images=7*len(people),pooled=pooled,conditions=by_hz)


def observed(folder,name):
    archive = folder/(name+".zip")
    meta = json.loads((ROOT/"reports/recreation-checks.json").read_bytes())[name]
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=meta["sha256"]:
        raise ValueError("Archive changed")
    people = defaultdict(lambda:defaultdict(list))
    seen = set()
    with zipfile.ZipFile(archive) as z:
        for i,entry in enumerate(sorted(z.infolist(),key=lambda e:e.filename)):
            match = TRIAL.fullmatch(Path(entry.filename).name)
            if not match:
                continue
            person,condition,trial = match.groups()
            if (person,trial) in seen:
                raise ValueError("Repeated trial")
            seen.add((person,trial))
            with Image.open(io.BytesIO(z.read(entry))) as im:
                if im.width!=im.height:
                    raise ValueError("Non-square image")
                a = im.convert("L").resize((192,192),Image.Resampling.LANCZOS)
                people[person][CODES[condition]].append(measure(np.asarray(a)/255.,SEED+i+1000))
    if len(people)!=meta["participants"] or len(seen)!=meta["trials"]:
        raise ValueError("Unexpected cohort size")
    return dict(sha256=digest,**summarize(people))


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())


def report(prediction,folder):
    if prediction!=forward():
        raise ValueError("Prediction changed")
    studies = {s:observed(folder,s) for s in ("drawings","interface")}
    bounds = [s["pooled"][k]["ci95"] for s in studies.values() for k in ("primary","adjusted")]
    return dict(format="bressloff-center-v1",model_family="bressloff_orientation_hypercolumn",
                source_key="hewitt_grove_seth_schwartzman_2026_2gtsy_v1",
                implementation_status="exploratory secondary image comparison",
                public_claim_level="geometry only",calibration_claim_allowed=False,
                rights_status="aggregated image statistics and generated model metrics only",
                seed=SEED,bootstrap=10000,model=prediction,studies=studies,
                directional_agreement=agrees(prediction["means"]["primary"],bounds))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prediction",type=Path,required=True)
    cli.add_argument("--folder",type=Path,default=ROOT/"private/empirical")
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    if args.out:
        write(args.out,report(json.loads(args.prediction.read_bytes()),args.folder))
    else:
        write(args.prediction,forward())
