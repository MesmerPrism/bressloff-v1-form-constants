"""Frozen forward runs, followed by paired comparison of aggregate image structure."""
import argparse
import base64
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

from recreations import CODES, TRIAL, features, ROOT

NAMES = ("rule", "coupled", "adaptation", "relay", "boundary", "pinwheel",
         "variation", "opponent", "context")
PRIMARY = (11,40,80,18)
EXTRA = (3,8,10,15,20,25,30,33)
BANDS = ("fine12", "fine16")


def spectrum(image):
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Square image required")
    n = len(image)
    h = np.hanning(n)
    window = h[:, None]*h
    work = (image-np.sum(image*window)/window.sum())*window
    freq = np.fft.fftfreq(n, 1/n)
    radii = np.hypot(freq[None,:], freq[:,None])
    spectrum2 = abs(np.fft.fft2(work))**2/n**4
    band = (radii>=2)&(radii<=32)
    total = spectrum2[band].sum()
    if total < 1e-20:
        return (0.,0.)
    return tuple(spectrum2[band&(radii>=cut)].sum()/total for cut in (12,16))


def paired(x):
    x = np.asarray(x, dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or len(x)<2 or not np.isfinite(x).all():
        raise ValueError("Expected complete paired groups")
    d = x[:,0]-x[:,1]
    samples = np.random.default_rng(20261212).choice(d, (10000,len(d)), replace=True)
    return dict(n=len(d), means=x.mean(0).tolist(), difference=d.mean(),
                paired_sem=d.std(ddof=1)/np.sqrt(len(d)),
                ci95=np.quantile(samples.mean(1),[.025,.975]).tolist())


def decision(resolved, change, intervals):
    if not resolved:
        return "unresolved_model"
    if any(a<=0<=b for a,b in intervals):
        return "uncertain_observations"
    signs = {np.sign(a) for a,b in intervals}
    if len(signs)!=1:
        return "conflicting_observations"
    if not change:
        return "no_change"
    return "same_direction" if np.sign(change) in signs else "opposite"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def observations(folder):
    previous = json.loads((ROOT/"reports/recreation-checks.json").read_bytes())
    studies = {}
    for study in ("drawings","interface"):
        archive = folder/(study+".zip")
        if sha(archive) != previous[study]["sha256"]:
            raise ValueError("Study archive changed")
        rows = defaultdict(lambda: defaultdict(list))
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                match = TRIAL.fullmatch(Path(info.filename).name)
                if match is None:
                    continue
                person, code, _ = match.groups()
                with Image.open(io.BytesIO(z.read(info))) as im:
                    values = np.asarray(im.convert("L"), dtype=float)/255
                rows[person][CODES[code]].append(spectrum(values))
        if (len(rows)!=previous[study]["participants"] or
            any([len(row[h]) for h in (11,40,80)]!=[3,3,1] for row in rows.values())):
            raise ValueError("Incomplete paired data")
        x = np.array([[np.mean(row[h], axis=0) for h in (11,40,80)] for row in rows.values()])
        studies[study] = {band:paired(x[:,:,i]) for i,band in enumerate(BANDS)}
    return studies


def forward(path):
    core = sha(ROOT/"viewer/coupled-core.js")
    protocol = sha(ROOT/"docs/COUPLED_PROTOCOL.md")
    expected = {(name,dt,hz,seed) for name in NAMES
                for dt in ((1,.5) if name in NAMES[:2] else (1,))
                for hz in PRIMARY+(EXTRA if name in NAMES[:2] and dt==1 else ())
                for seed in range(1,5)}
    results = defaultdict(list)
    with path.open("r", encoding="ascii") as f:
        for line in f:
            run = json.loads(line)
            if (run["protocol"]!=protocol or run["core"]!=core or len(run["frames"])!=4
                    or run["drive"]!=.8 or run["gain"]!=(0 if run["name"]=="rule" else 2)):
                raise ValueError("Run does not match the fixed protocol")
            key = (run["name"],run["dt"],run["frequency"])
            expected.remove((*key,run["seed"]))
            samples = []
            for frame in run["frames"]:
                values = np.frombuffer(base64.b64decode(frame["image"],validate=True),
                                       dtype="<f4").astype(float).reshape(192,192)
                shape = features(values)
                samples.append([frame["sd"],shape["contrast"],shape["ring_bias"],*spectrum(values)])
            row = dict(zip(("spatial_sd","contrast","orientation",*BANDS),np.mean(samples,axis=0)))
            row["seed"]=run["seed"]
            row["phase_change"]=np.mean([f["change"] for f in run["frames"][1:]])
            results[key].append(row)
    if expected:
        raise ValueError(f"{len(expected)} runs missing")
    conditions = []
    for (name,dt,hz),runs in sorted(results.items()):
        avg = {k:np.mean([r[k] for r in runs]) for k in runs[0] if k!="seed"}
        conditions.append(dict(name=name,dt=dt,hz=hz,means=avg,runs=runs))
    return dict(core_sha256=core,protocol_sha256=protocol,conditions=conditions)


def compare(predictions,studies):
    groups = {(r["name"],r["dt"],r["hz"]):r for r in predictions["conditions"]}
    contrasts = []
    for name,dt in sorted(set(k[:2] for k in groups)):
        pair = [groups[name,dt,h] for h in (11,40,80)]
        resolved = bool(all(r["means"]["spatial_sd"]>=.001 for r in pair[:2]))
        metrics = {}
        for band in BANDS:
            x = [[next(r[band] for r in row["runs"] if r["seed"]==seed)
                  for row in pair] for seed in range(1,5)]
            stats = paired(x)
            intervals = [s[band]["ci95"] for s in studies.values()]
            stats["decision"] = decision(resolved,stats["difference"],intervals)
            metrics[band]=stats
        contrasts.append(dict(name=name,dt=dt,resolved=resolved,**metrics))
    return dict(format="coupled-benchmark-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1",implementation_status="experimental",
                public_claim_level="exploratory_comparison",rights_status="aggregates_and_generated_metrics_only",
                calibration_claim_allowed=False,frequency_order_hz=[11,40,80],observations=studies,
                contrasts=contrasts,**predictions)


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=ROOT/"private/empirical")
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    # Persist all model measurements before opening the two archives.
    forecasts=forward(args.folder/"forward.ndjson")
    save(args.folder/"frozen-predictions.json",forecasts)
    save(args.out,compare(forecasts,observations(args.folder)))
