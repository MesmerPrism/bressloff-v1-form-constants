"""Static, shape and equal-on-time rhythm controls for temporal.py."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.special import expit
from empirical import pulses
from temporal import ROOT, compile_solver, transform, solve, drive


def irregular(mode, seed, n, case):
    # Build once on a common fine grid. Smooth edges with a 1 ms Gaussian,
    # then subsample the same input for both RK4 convergence runs.
    raw = .8*pulses(10,mode,seed,6,.125)
    f = np.fft.rfftfreq(len(raw),.000125)
    y = np.fft.irfft(np.fft.rfft(raw)*np.exp(-.5*(2*np.pi*f*.001)**2))
    if n not in (200,400):
        raise ValueError("Use 200 or 400 steps per 100 ms")
    return transform(y,1/6,case,"native")[::400//n]


def waveform(shape, n, amplitude):
    phase = np.sin(np.arange(2*n)*np.pi/n)
    if shape == "sine":
        return amplitude*(1+phase)/2
    if shape == "square":
        return amplitude*expit(50*phase)
    raise ValueError(shape)


def controls(exe):
    base = float(drive(11,4096,"baseline","native").mean())
    dc = []
    for mean in [0.,base,.24,.4]:
        dc.append([solve(exe,10,np.full(n*2,mean)) for n in (200,400)])
    cells = json.loads((ROOT/"reports/empirical-validation.json").read_bytes())["amaya"]["observed"]["cells"]
    ratings = {c["mode"]:c["score"] for c in cells if c["hz"]==10}
    outcomes = {}
    for case in ["baseline","retinal","adaptation","relay_10","cascade"]:
        rhythms = {}
        for mode in "RNF":
            rates = [[solve(exe,10,irregular(mode,seed,n,case),steps=n)["rate"]
                      for n in (200,400)] for seed in range(1 if mode=="R" else 4)]
            rhythms[mode] = dict(rates=rates,mean=float(np.mean(rates,axis=0)[1]))
        shapes = []
        for amp in [2*base,.8]:
            rates = {shape:[solve(exe,11,transform(waveform(shape,n,amp),11,case,"native"))["rate"]
                            for n in (180,360)] for shape in ["square","sine"]}
            shapes.append(dict(mean=amp/2, rates=rates,
                               square_minus_sine=rates["square"][1]-rates["sine"][1]))
        outcomes[case] = dict(rhythms=rhythms,shapes=shapes)
        print(case,[round(r["mean"],3) for r in rhythms.values()],
              [round(r["square_minus_sine"],3) for r in shapes],flush=True)
    return dict(format="temporal-controls-v1",model_family="rule_orientation_reduced_hybrid",
                source_key="coupled_protocol_v1_hewitt_2026_amaya_2023",
                implementation_status="exploratory_rhythm_and_shape_tests",public_claim_level="diagnostic",
                rights_status="generated_metrics_and_group_means_only",calibration_claim_allowed=False,
                dc=dc, observed_10_hz=ratings, rhythm_hz=10, shape_hz=11,
                rhythm_steps=[200,400],shape_steps=[180,360],cases=outcomes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = controls(compile_solver(Path(tmp)))
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",
                        encoding="utf-8",newline="\n")
