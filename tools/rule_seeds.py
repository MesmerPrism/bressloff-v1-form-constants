"""Probe Rule Figure 4 seed sensitivity using the browser's quantized frames."""
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from regenerate import ROOT


def spectrum(frames):
    """Pool power over time and pair each frequency with its complex conjugate."""
    power = (abs(np.fft.fft2(frames)) ** 2).mean(axis=0)
    power[0, 0] = 0.
    if power.sum() <= 1e-12:
        return None
    h, w = power.shape
    mirrored = power[np.ix_((-np.arange(h)) % h, (-np.arange(w)) % w)]
    paired = power + mirrored
    # DC and Nyquist intersections are their own conjugates.
    paired[np.ix_((2*np.arange(h)) % h == 0, (2*np.arange(w)) % w == 0)] *= 0.5
    i, j = np.unravel_index(paired.argmax(), power.shape)
    x = int(round(np.fft.fftfreq(w)[j]*w))
    y = int(round(np.fft.fftfreq(h)[i]*h))
    if x < 0 or (x == 0 and y < 0):
        x, y = -x, -y
    return {"wavevector": [x, y], "cycles": float(np.hypot(x, y)),
            "stripe_angle_deg": float((np.degrees(np.arctan2(y, x)) + 90) % 180),
            "paired_power_fraction": float(paired[i, j] / power.sum())}


def simulate(output, period, dt, seed):
    exe = ROOT / "rust-v1-sim/target/release" / ("bressloff-v1.exe" if os.name == "nt" else "bressloff-v1")
    args = ["export", "--generator", "rule_flicker", "--n", "40", "--frames", "97",
            "--t", str(12*period), "--rule-stim-period-ms", str(period),
            "--rule-stim-amplitude", "0.8", "--rule-stim-i-fraction", "0",
            "--rule-seed-pattern", "random", "--rule-seed-strength", "0.04",
            "--preview-step", str(dt), "--seed", str(seed), "--no-trim-warmup"]
    subprocess.run([exe, *args, "--out", output], check=True, stdout=subprocess.DEVNULL)
    payload = json.loads(output.read_bytes())
    params = payload["params"]
    if (params["rule_seed_pattern"] != "random" or params["seed"] != seed or
            params["preview_step"] != dt or params["rule_stim_period_ms"] != period or
            not np.allclose(payload["times"], np.arange(97)*period/8)):
        raise ValueError("Unexpected export parameters")
    pixels = base64.b64decode(payload["data_base64"], validate=True)
    frames = np.frombuffer(pixels, np.uint8).reshape(97, 40, 40)
    return {"period_ms": period, "dt_ms": dt, "seed": seed,
            "last_four_cycles": spectrum(frames[-32:]),
            "response_mode": payload["rule"]["response_mode"],
            "corr_t": payload["rule"]["temporal_corr_t"],
            "corr_2t": payload["rule"]["temporal_corr_2t"]}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "frames.json"
        rows = [simulate(output, period, dt, seed) for period in (55, 60)
                for dt in (0.5, 0.25) for seed in range(1, 9)]
    print(json.dumps({"model_family": "rule_flicker_ei", "source_key": "rule-2011",
                      "implementation_status": "finite-time random-seed comparison",
                      "public_claim_level": "diagnostic", "calibration_claim_allowed": False,
                      "rights_status": "generated measurements only", "rows": rows},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
