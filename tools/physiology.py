"""Evaluate descriptive temporal filters on the Nakanishi et al. 2015 EEG epochs."""
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/"private"/"empirical"/"nakanishi"
COMMIT = "2d4e281a430b4676f75c9270db839e963f172da5"
SOURCE = f"https://raw.githubusercontent.com/mnakanishi/12JFPM_SSVEP/{COMMIT}/data"
HASHES = (
    "dea3eecb45cf9295e41b1eb1dfca0d63febf3537a0e35f5036aba5cde661c9e5",
    "d36e829c2e2d28f650ee424b0558db41f9db5236146700197395b01eef1bb4b4",
    "60be5572f58c83aba05312003847bcab9c3d7004f888ed74685d5b61c1aabf0d",
    "bbeaca8d516c9a958d4eac30211b771d30ead1404707744e77e226a08c45204e",
    "ae516f18fb3c40f953a3e46e338f0d28a4bcdc79e63b5ff688f46db16729e501",
    "647cd71eaac5085725024a65105fad1629c7c2bd8a478784999b767c5f40b589",
    "858e094341c9be47e133dcfdee3ecd4d216ee3de1812832115c7b231cfff0b64",
    "7a2ef2dfbedda89ec22a32b1f20083c9fd44ff6b2dfa298389985faf831f983f",
    "03349983da36e4c619a44998453db5bfb7ca067dbee63e7b98050558dcb23396",
    "e71f4968ee954d39ea184ae34611e4d2e43ea5f473f1825a73b28b09157e72ee",
)
FREQUENCIES = np.array([9.25, 11.25, 13.25, 9.75, 11.75, 13.75,
                        10.25, 12.25, 14.25, 10.75, 12.75, 14.75])
F = np.sort(FREQUENCIES)
ONSET = 38  # MATLAB sample 39
START = ONSET + round(.135*256)
MODELS = ("constant", "linear_trend", "single_pole", "resonance")


def read_subject(i, fetch):
    path = CACHE/f"s{i}.mat"
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"{path.name} missing. Use --download to cache source EEG.")
        with urlopen(f"{SOURCE}/{path.name}", timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != HASHES[i-1]:
            raise ValueError(f"{path.name} download checksum mismatch")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[i-1]:
        raise ValueError(f"{path.name} cache checksum mismatch")
    return loadmat(path, variable_names=["eeg"])["eeg"]


def extract(x, start=START):
    """Amplitude of the repeat-averaged EEG, then average over electrodes."""
    if x.shape != (12, 8, 1114, 15) or not np.isfinite(x).all():
        raise ValueError("Expected finite EEG in target, electrode, sample, trial order")
    n = 1024
    means = x[:, :, start:start+n, :].mean(axis=-1)
    bins = np.rint(4*FREQUENCIES).astype(int)
    # Four seconds give exact bins for every tagged frequency.
    amplitudes = (2/n)*np.abs(np.fft.rfft(means, axis=-1)[..., bins]).mean(axis=1)
    diagonal = np.diag(amplitudes)
    other = (amplitudes.sum(axis=0)-diagonal)/11
    order = np.argsort(FREQUENCIES)
    return diagonal[order], other[order]


def splits(key):
    if key == "interleaved":
        labels = np.arange(12) % 3
    elif key == "blocked":
        labels = np.arange(12) // 4
    else:
        raise ValueError(key)
    return [labels == j for j in range(3)]


def fit(model, y, train):
    """Least squares on training points only. Search shape, profile out scale."""
    if model == "constant":
        c = float(np.mean(y[train]))
        return np.full_like(F, c), dict(level=c)
    if model == "linear_trend":
        slope, intercept = np.polyfit(F[train], y[train], 1)
        return slope*F+intercept, dict(slope_per_hz=float(slope), intercept=float(intercept))
    if model == "single_pole":
        cutoff = np.geomspace(1, 100, 201)
        templates = 1/np.hypot(1, F/cutoff[:, None])
    elif model == "resonance":
        f0, quality = (a.ravel() for a in np.meshgrid(np.linspace(6, 20, 141),
                                                     np.linspace(.5, 10, 39)))
        ratio = F/f0[:, None]
        templates = 1/np.hypot(1-ratio**2, ratio/quality[:, None])
    else:
        raise ValueError(model)
    profiles = templates[:, train]
    target = y[train]
    gains = (profiles @ target) / np.sum(profiles**2, axis=1)
    cost = np.sum((gains[:, None]*profiles-target)**2, axis=1)
    best = int(np.argmin(cost))
    params = dict(gain=float(gains[best]))
    if model == "single_pole":
        params.update(cutoff_hz=float(cutoff[best]))
    else:
        params.update(natural_hz=float(f0[best]), quality=float(quality[best]))
    return templates[best]*gains[best], params


def rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def score(model, y, key):
    prediction = np.empty_like(F)
    folds = []
    for held in splits(key):
        p, parameters = fit(model, y, ~held)
        prediction[held] = p[held]
        folds.append(dict(held_hz=F[held].tolist(), parameters=parameters,
                          rmse=rmse(p[held]-y[held])))
    return dict(predicted=prediction.tolist(), folds=folds, rmse=rmse(prediction-y),
                mae=float(np.mean(abs(prediction-y))))


def joint_validation(model, series):
    """Withhold both a subject and interleaved frequency bins."""
    errors = np.empty_like(series)
    for i, subject in enumerate(series):
        y = np.delete(series, i, axis=0).mean(axis=0)
        pred = score(model, y, "interleaved")["predicted"]
        errors[i] = subject-pred
    return rmse(errors)


def summarize(series, others):
    y = series.mean(axis=0)
    off = others.mean(axis=0)
    fits = {}
    for model in MODELS:
        full, params = fit(model, y, np.ones(12, dtype=bool))
        fits[model] = dict(all_points_parameters=params, all_points_curve=full.tolist(),
                           all_points_rmse=rmse(full-y),
                           interleaved=score(model, y, "interleaved"),
                           blocked=score(model, y, "blocked"),
                           joint_participant_frequency_rmse=joint_validation(model, series))
    return dict(attended_mean=y.tolist(), attended_sem=(series.std(0, ddof=1)/np.sqrt(len(series))).tolist(),
                other_target_mean=off.tolist(), peak_hz=float(F[np.argmax(y)]),
                overall_attended_mean=float(y.mean()), overall_other_target_mean=float(off.mean()),
                participants_with_larger_attended_mean=int(np.sum(series.mean(1)>others.mean(1))),
                models=fits)


def report(fetch=False):
    delayed, onset = [], []
    for i in range(1, 11):
        eeg = read_subject(i, fetch)
        delayed.append(extract(eeg))
        onset.append(extract(eeg, ONSET))
    return dict(format="human-ssvep-frequency-check-v1", model_family="human_ssvep_temporal_response",
                source_key="nakanishi_et_al_2015", implementation_status="independent_numerical_probe",
                public_claim_level="exploratory_diagnostic", calibration_claim_allowed=False,
                rights_status="derived_group_metrics_only",
                paper="https://doi.org/10.1371/journal.pone.0140703",
                dataset=f"https://github.com/mnakanishi/12JFPM_SSVEP/tree/{COMMIT}",
                participants=10, trials_per_target=15, channels=8, sample_rate_hz=256, samples=1024,
                amplitude_units="EEG archive units", frequency_hz=F.tolist(),
                onset_index_zero_based=ONSET, primary_start_index_zero_based=START,
                primary=summarize(*np.asarray(delayed).transpose(1, 0, 2)),
                onset_sensitivity=summarize(*np.asarray(onset).transpose(1, 0, 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--download", action="store_true", help="Cache missing source MAT files")
    args = parser.parse_args()
    data = json.dumps(report(args.download), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(data+"\n", encoding="utf-8", newline="\n")
    else:
        print(data)


if __name__ == "__main__":
    main()
