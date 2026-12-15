"""Matched drive and pulse-shape tests for the frozen coupled field. Offline only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from scipy.optimize import brentq

from coupled_growth import operators

ROOT = Path(__file__).resolve().parents[1]
CASES = ("baseline", "retinal", "adaptation", "relay_10", "cascade",
         "relay_8", "relay_9", "relay_11", "relay_12")
CONTROLS = ("native", "matched", "amplitude")


def filters(name, frequency):
    """Steady-state transfer from stimulus to signed E input. Time in seconds."""
    s = 2j*np.pi*frequency
    retinal = (1+.010*s)**-2
    adaptation = 1 - .75/(1+.140*s) * (np.asarray(frequency) != 0)
    if name == "baseline":
        return 1.
    if name == "retinal":
        return retinal
    if name == "adaptation":
        return adaptation
    if name == "cascade":
        return retinal * filters("relay_10", frequency) * adaptation
    if name in CASES and name.startswith("relay_"):
        f0 = int(name.split("_")[1])
        z = 1+s*2/(2*np.pi*f0)
        return 4*z/(z*z+3)
    raise ValueError(name)


def transform(raw, hz, name, control):
    freqs = np.arange(len(raw)//2+1)*hz
    y = np.fft.irfft(np.fft.rfft(raw)*filters(name, freqs), n=len(raw))
    mean = raw.mean()
    if control == "native":
        return y
    if control == "matched":
        return mean + (y-mean)*(raw.std()/y.std())
    if control == "amplitude":
        return mean + (raw-mean)*(y.std()/raw.std())
    raise ValueError(control)


def drive(hz, n, name, control, duty=None):
    if hz <= 0 or n < 32 or hz*2 != round(hz*2):
        raise ValueError("Expected whole cycles over two seconds and at least 32 steps")
    phase = np.sin(np.arange(2*n)*np.pi/n)
    threshold = .8
    if duty is not None:
        threshold = brentq(lambda x: expit(50*(phase-x)).mean()-duty, -2, 2)
    raw = .8*expit(50*(phase-threshold))
    return transform(raw, hz, name, control)


def compile_solver(folder):
    exe = folder/"temporal_solver.exe"
    subprocess.run(["rustc", "-O", str(Path(__file__).with_name("temporal_solver.rs")),
                    "-o", str(exe)], check=True, cwd=folder)
    return exe


def solve(exe, hz, y, steps=None):
    k, ge, gi, h2 = operators()
    modes = np.stack((ge, gi, np.sqrt(h2)), axis=1)[1:]
    n = steps or len(y)//2
    if len(y) not in (2*n, 12*n*hz) or n < 32 or not np.isfinite(y).all():
        raise ValueError("Expected one cycle or a complete six-second record")
    stream = np.r_[hz, n, len(y), y, modes.ravel()]
    out = subprocess.run([str(exe)], input=" ".join(map(str, stream)), text=True,
                         check=True, stdout=subprocess.PIPE)
    v = np.fromstring(out.stdout, sep=" ").reshape(len(modes), 10)
    norm = np.linalg.svd(v[:,1:].reshape(-1,3,3), compute_uv=False)[:,0]
    rates = (v[:,0]+np.log(norm))/4
    idx = np.argmax(rates)
    return dict(rate=float(rates[idx]), mode=k[1+idx].tolist(),
                growing=int((rates>0).sum()), steps=n, mean=float(y.mean()),
                rms_ac=float(y.std()), minimum=float(y.min()), maximum=float(y.max()))


def compare(hz, rates, observations):
    if len(hz) != len(rates) or np.ptp(rates) == 0:
        raise ValueError("Require one nonconstant curve")
    return dict(peak_hz=hz[np.argmax(rates)], rho={
        k:float(spearmanr(rates, v).statistic) for k,v in observations.items()})


def inputs():
    vhq = json.loads((ROOT/"reports/vhq-growth.json").read_bytes())
    amaya = json.loads((ROOT/"reports/empirical-validation.json").read_bytes())
    regular = [v for v in amaya["amaya"]["observed"]["cells"] if v["mode"] == "R"]
    return dict(vhq=dict(hz=vhq["frequencies_hz"], duty=None,
                         observed={key:vhq["samples"]["included"]["metrics"][key]["means"]
                                   for key in ("geometric","detail")}),
                sves=dict(hz=[v["hz"] for v in regular], duty=.30,
                          observed=dict(geometry=[v["score"] for v in regular])))


def evaluate(exe, data):
    hz = data["hz"]
    cache = {}
    for case in CASES:
        results = {}
        for control in CONTROLS:
            pairs = []
            for f in hz:
                pair = []
                for scale in [1,2]:
                    n = scale*max(128, round(1000/f))
                    y = drive(f,n,case,control,data["duty"])
                    key = f,n,y.round(12).tobytes()
                    if key not in cache:
                        cache[key] = solve(exe,f,y)
                    pair.append(cache[key])
                pairs.append(pair)
            rates = [x[1]["rate"] for x in pairs]
            summary = compare(hz,rates,data["observed"])
            if 80 in hz:
                summary["rho_without_80"] = compare(hz[:-1],rates[:-1],
                    {k:v[:-1] for k,v in data["observed"].items()})["rho"]
            summary.update(points=[dict(**b, coarse_rate=a["rate"]) for a,b in pairs],
                           max_change=max(abs(a["rate"]-b["rate"]) for a,b in pairs),
                           flips=sum(int((a["rate"]>0)!=(b["rate"]>0)) for a,b in pairs))
            results[control] = summary
            if case == "baseline":
                break
        data.setdefault("curves",{})[case] = results
        print(case, results["native"]["peak_hz"], results["native"]["rho"],
              np.round([item["rate"] for item in results["native"]["points"]],2),flush=True)


def report():
    datasets = inputs()
    with tempfile.TemporaryDirectory() as tmp:
        exe = compile_solver(Path(tmp))
        for data in datasets.values():
            evaluate(exe,data)
    paths = ["reports/vhq-growth.json","reports/empirical-validation.json",
             "tools/temporal.py","tools/temporal_solver.rs","tools/coupled_growth.py"]
    return dict(format="temporal-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1_hewitt_2026_amaya_2023",
                implementation_status="exploratory_input_filters",public_claim_level="diagnostic",
                rights_status="generated_metrics_and_group_means_only",calibration_claim_allowed=False,
                sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                warm_s=2,measurement_s=4,units="max_nonzero_mode_log_gain_per_second",
                datasets=datasets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    args.out.write_text(json.dumps(report(),indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
