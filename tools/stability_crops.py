"""Re-register private Bressloff panels using PDF image and clipping bounds.

Run python tools/stability_crops.py, then
python tools/extract_bressloff_source_profiles.py --config private/figure-targets/source-mask-v2.json

Requires PyMuPDF, Pillow and NumPy. Existing renders are at 160 dpi.
The original config supplies panel identities and approximate centers only.
Fit hints are private exploratory measurements, never model defaults.
"""
import base64
import json
import math
import re
from pathlib import Path

import fitz
import numpy as np
from PIL import Image

from extract_bressloff_source_profiles import normalize_entry
from stability_targets import ROOT, SOURCE

PRIVATE = ROOT / "private/figure-targets"
ORIGINAL = PRIVATE / "source-mask-config.json"
OUTPUT = PRIVATE / "source-mask-v2.json"
SCALE = 160 / 72


def rectangles(page):
    """Return unique square-ish panel bounds, ignoring labels and margins."""
    images = [item["bbox"] for item in page.get_image_info()]
    clips = (path["scissor"] for path in page.get_drawings(extended=True)
             if path["type"] == "clip")
    return {
        tuple(round(v * SCALE) for v in rect)
        for rect in [*images, *clips]
        if 135 < rect[2] - rect[0] < 145 and 135 < rect[3] - rect[1] < 145
    }


def register(page, entries):
    boxes = rectangles(page)
    if len(boxes) != len(entries):
        raise ValueError(f"Expected {len(entries)} PDF panels and got {len(boxes)}")
    for entry in entries:
        old = entry["crop_box"]
        matches = [box for box in boxes if all(
            abs(box[i]+box[i+2]-old[i]-old[i+2]) < 48 for i in (0, 1)
        )]
        if len(matches) != 1:
            raise ValueError(f"Ambiguous panel registration for {entry['preset_id']}")
        box = matches[0]
        boxes.remove(box)
        entry.update(crop_box=list(box), autocrop=False, crop_qa_status="pdf-bounds-registered")


def spectral_hints(profile):
    """Estimate angular harmonics and log-radius slopes in a common annulus.

    The angular count is the vertical component of the cortical wavevector.
    Correct the radial component for alpha/beta before inferring the normal.
    Contoured masks can have harmonics of the underlying mode.
    """
    a = np.frombuffer(base64.b64decode(profile["binary_mask"]), dtype=np.uint8)
    a = a.reshape(192, 192)
    theta = np.arange(720) * (2 * np.pi / 720)
    log_r = np.linspace(math.log(16), math.log(90), 256)
    r = np.exp(log_r[:, None])
    y = np.rint(95.5 - r * np.sin(theta)).astype(int)
    x = np.rint(95.5 + r * np.cos(theta)).astype(int)
    angular = np.fft.rfft(a[y, x] / 255, axis=1) / len(theta)
    power = np.mean(np.abs(angular), axis=0)
    peaks = []
    for n in np.argsort(-power[1:])[:4] + 1:
        # Zero padding only interpolates the DFT. Peak estimates are approximate.
        index = np.argmax(abs(np.fft.fft(angular[:, n], n=4096)))
        k = 2*np.pi*np.fft.fftfreq(4096, log_r[1]-log_r[0])[index]
        radial = k * (1.589/2) / (3/math.pi)
        peaks.append({
            "cycles": int(n),
            "magnitude": round(float(power[n]), 5),
            "normal_deg": round(math.degrees(math.atan2(n, radial)), 2),
            "scale_for_twelve_waves": round(math.hypot(n, radial)/12, 3),
        })
    return {
        "dominant_bin_deg": profile["lattice_angle_degrees"],
        "angular_peaks": peaks,
        "interpretation": "Candidate harmonics only. The first mode need not be fundamental.",
    }


def main():
    config = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    targets = config["targets"]
    if len(targets) != 16 or len({e["preset_id"] for e in targets}) != 16:
        raise ValueError("Expected 16 distinct source presets")
    pages = {}
    for entry in targets:
        match = re.fullmatch(r"bressloff-2001-page-(\d+)\.png", entry["source_image_path"])
        if not match:
            raise ValueError("Unexpected source render")
        pages.setdefault(int(match[1]), []).append(entry)
    with fitz.open(SOURCE) as pdf:
        for number, entries in pages.items():
            page = pdf[number-1]
            with Image.open(PRIVATE / entries[0]["source_image_path"]) as render:
                if render.size != tuple(math.ceil(v*SCALE) for v in page.rect[2:]):
                    raise ValueError("Source renders must use 160 dpi")
            register(page, entries)
    for entry in targets:
        profile = normalize_entry(OUTPUT, entry, 16, 24)
        if not 0 < profile["active_fraction"] < 1:
            raise ValueError("Empty or saturated mask")
        hints = spectral_hints(profile)
        entry["private_fit_hints"] = hints
        peaks = [(p["cycles"], p["normal_deg"], p["scale_for_twelve_waves"])
                 for p in hints["angular_peaks"][:3]]
        print(entry["preset_id"], hints["dominant_bin_deg"], peaks)
    OUTPUT.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
