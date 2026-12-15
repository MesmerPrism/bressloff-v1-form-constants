"""Model/observation comparisons. Numerical stimuli only. No subject records exported."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from scipy.signal import find_peaks

FREQUENCIES = (3, 8, 10, 18)
MODES = "RNF"
DEFAULT = Path(__file__).resolve().parents[1]/"reports/empirical-validation.json"


def aggregate(rows):
    cells = {}
    people = set()
    for person, mode, freq, session, items in rows:
        key = (person, mode, freq, session)
        if key in cells or len(items) != 4 or not all(0 <= v <= 100 for v in items):
            raise ValueError("Invalid questionnaire row")
        cells[key] = np.mean(items)
        people.add(person)
    results = []
    for mode in MODES:
        for freq in FREQUENCIES:
            try:
                scores = np.array([[cells.pop((p, mode, freq, s)) for s in (1, 2)]
                                   for p in sorted(people)]).mean(1)
            except KeyError as exc:
                raise ValueError("Incomplete paired design") from exc
            results.append(dict(mode=mode, hz=freq, score=scores.mean(),
                                sem=scores.std(ddof=1)/np.sqrt(len(scores)), n=len(scores)))
    if cells:
        raise ValueError("Unexpected conditions")
    return results


def workbook(path):
    import openpyxl
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    records = book["FlickerLightStudy"].values
    if next(records)[9:13] != ("tunnels", "spirals", "grids", "cobwebs"):
        raise ValueError("Unexpected questionnaire")
    result = aggregate((r[0], r[1], int(r[2]), int(r[3]), r[9:13]) for r in records)
    book.close()
    return dict(cells=result, workbook_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def pulses(hz, mode, seed, seconds, dt):
    """Fractional bin integrals. Each one-second block has exactly 300 ms on."""
    rng = np.random.default_rng(seed)
    size = int(round(1000/dt))
    if size*dt != 1000:
        raise ValueError("dt must partition one second")
    waveform = np.zeros((seconds, size))
    width = 300/hz
    for part in waveform:
        if mode == "R":
            gaps = np.full(hz, 700/hz)
        elif mode == "N":
            gaps = np.maximum(0., rng.normal(1., .45, hz))
            gaps *= 700/gaps.sum()
        elif mode == "F":
            gaps = np.full(hz, max(100/hz, 10.))
            random = np.arange(hz) % 2 == 1
            random[-1] = True
            weights = rng.exponential(size=random.sum())
            gaps[random] = weights*((700-gaps[~random].sum())/weights.sum())
        else:
            raise ValueError(mode)
        for t in np.r_[0., np.cumsum(width+gaps)[:-1]]:
            a, b = t/dt, (t+width)/dt
            idx = np.arange(int(a), min(size, int(np.ceil(b))))
            # Two abutting pulses can occupy different fractions of one bin.
            part[idx] += np.minimum(b, idx+1)-np.maximum(a, idx)
        np.clip(part, 0., 1., out=part)
    return waveform.ravel()


def propagation(field, dt, path):
    """Track only resolved directional waves. Equal sidebands imply no signed speed."""
    centered = field-field.mean(1, keepdims=True)
    modes = np.fft.rfft(centered, axis=1)/field.shape[1]
    k = 1+int(np.mean(abs(modes[:, 1:])**2, axis=0).argmax())
    power = abs(np.fft.fft(modes[:, k])/len(field))**2
    j = int(power.argmax())
    f = np.fft.fftfreq(len(field), dt/1000)[j]
    asymmetry = abs(power[j]-power[-j])/max(power[j]+power[-j], 1e-30)
    rms = np.sqrt(power[j]+power[-j]) if j else np.sqrt(power[0])
    resolved = bool(rms >= .001 and asymmetry >= .5 and j)
    return dict(cycles=k, peak_hz=f, peak_rms=rms, sideband_asymmetry=asymmetry,
                speed_mm_s=-f*path/k if resolved else None)


def ring(cases, seconds, dt, drive, noise=.01, path_mm=None):
    """Read out the second half after warm-up. Optional 1 mm/cell projection."""
    n = 64 if path_mm is None else round(path_mm)
    stimulus = np.stack([pulses(*case, seconds, dt) for case in cases], 1)
    dist = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    dist = np.minimum(dist, n-dist)

    def kernel(s):
        w = np.exp(-(dist/s)**2)*(dist <= 3*s)
        return w/w.sum(0)

    we, wi = kernel(2), kernel(5)
    e = np.array([.2+noise*np.random.default_rng(seed+100).normal(size=n)
                  for _, _, seed in cases])
    i = np.full_like(e, .2)
    length = len(stimulus)//2
    contrast, fundamental = np.zeros(len(e)), np.zeros(len(e), complex)
    power = np.zeros((len(e), n//2+1))
    frequency = np.array([c[0] for c in cases])
    frames = []
    for step, light in enumerate(stimulus):
        exc, inh = e@we, i@wi
        e += dt/10*(expit(10*exc-8.5*inh-2+drive*light[:, None])-e)
        i += dt/20*(expit(12*exc-3*inh-3.5)-i)
        if step >= length:
            if path_mm is not None:
                frames.append(e.copy())
            spectrum = np.fft.rfft(e, axis=1)/n
            power += abs(spectrum)**2/length
            contrast += e.std(1)/length
            fundamental += spectrum[:, 0]*np.exp(-2j*np.pi*frequency*(step*dt/1000))*2/length
    results = []
    for j, (hz, mode, seed) in enumerate(cases):
        k = int(power[j, 1:].argmax()+1)
        results.append(dict(hz=hz, mode=mode, seed=seed, contrast=contrast[j],
                            fundamental=abs(fundamental[j]),
                            spacing_cells=n/k if contrast[j] > 1e-5 else None))
    if frames:
        for row, field in zip(results, np.stack(frames, axis=1)):
            row["propagation"] = propagation(field, dt, path_mm)
    return results


def annulus():
    table = []
    for radius, speed in [(6.19, 34), (7.96, 33), (9.67, 33)]:
        path = 2*np.pi*radius*17.3/(radius+.75)
        table.append(dict(radius_deg=radius, reported_deg_s=speed, path_mm=path,
                          full_turn_at_56mm_s=path/56, half_turn_at_56mm_s=path/112,
                          mm_s_from_visual_arc=speed*17.3/(radius+.75)))
    return table


def experiment(observed, dt=.5, drive=.6):
    cells = observed["cells"]
    cases = [(c["hz"], c["mode"], seed) for c in cells for seed in range(4)]
    results = ring(cases, 4, dt, drive)
    model = np.array([r["contrast"] for r in results]).reshape(len(cells), -1)
    avg = model.mean(1)
    scores = [c["score"] for c in cells]
    rho = spearmanr(scores, avg).statistic
    diff = np.array([scores, avg]).reshape(2, 3, 4)
    contrasts = diff[:, :1]-diff[:, 1:]
    return dict(dt_ms=dt, effective_drive=drive, mean_contrast=avg.tolist(),
                seed_sd=model.std(1, ddof=1).tolist(), rank_correlation=rho,
                agreement_count=int(np.sum(contrasts[0]*contrasts[1] > 0)),
                comparison_count=8)


def report(observed):
    responses = ring([(freq, "R", 0) for freq in range(2, 51)], 4, .5, .6)
    indices = find_peaks([r["fundamental"] for r in responses])[0]
    projection = annulus()
    for row in projection:
        row["probes"] = ring([(10, "R", seed) for seed in range(4)], 4, .5, .6,
                             path_mm=row["path_mm"])
    return dict(format="empirical-validation-v1", model_family="rule_flicker_ei",
                source_key="amaya_2023_pearson_2016_gulbinaite_2024",
                implementation_status="independent_comparisons", public_claim_level="diagnostic",
                rights_status="aggregates_and_generated_metrics_only", calibration_claim_allowed=False,
                amaya=dict(observed=observed, probes=[experiment(observed, dt, drive)
                           for dt, drive in [(.5, .6), (.25, .6), (.5, .36)]]),
                pearson=dict(reported_mm_s=56, projection="Horton-Hoyt", rows=projection),
                mouse=dict(reported_hz=[8, 15, 33], reported_spacing_mm_at_30hz=1.,
                           ring_resonances_hz=[responses[k]["hz"] for k in indices], responses=responses))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workbook", type=Path, help="Original OSF SVES workbook, otherwise reuse aggregates")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    observed = (workbook(args.workbook) if args.workbook else
                json.loads(DEFAULT.read_bytes())["amaya"]["observed"])
    data = json.dumps(report(observed), indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(data, encoding="utf-8", newline="\n")
    else:
        print(data, end="")
