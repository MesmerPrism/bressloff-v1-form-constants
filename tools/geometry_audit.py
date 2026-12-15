"""Audit angular aliasing and mask alignment without exporting source images."""
import base64
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def compare_harmonics(a, b, order):
    """Return displacement in degrees modulo one cycle, plus both amplitudes."""
    if len(a) != len(b) or not 0 < 2 * order < len(a):
        raise ValueError("Both profiles must sample above the Nyquist rate")
    x, y = np.fft.rfft(np.stack([a, b]), axis=1)[:, order] / len(a)
    if min(abs(x), abs(y)) < 1e-6:
        return None
    return abs(np.degrees(np.angle(x * np.conj(y)))) / order, abs(x), abs(y)


def annulus(data, inner, outer):
    image = np.frombuffer(base64.b64decode(data, validate=True), np.uint8).reshape(192, 192)
    angles = np.arange(720) * np.pi / 360
    radius = np.arange(inner, outer)[:, None]
    x = np.rint(95.5 + radius * np.cos(angles)).astype(int)
    y = np.rint(95.5 - radius * np.sin(angles)).astype(int)
    return image[y, x].mean(axis=0) / 255


def main():
    report = json.loads((ROOT / "reports/figure-targets/bressloff-generated-stills.json").read_bytes())
    for row in report["stills"]:
        key = row["preset"]["id"]
        private = ROOT / "private/figure-targets/derived-v2" / (key + ".json")
        reference = json.loads(private.read_bytes())
        if reference["preset_id"] != key:
            raise ValueError("Profile identity mismatch")
        print(key)
        for lo, hi in [(24, 48), (48, 72), (72, 92)]:
            x = annulus(reference["binary_mask"], lo, hi)
            y = annulus(row["image"]["data_base64"], lo, hi)
            # Limit frequencies to the number resolvable around the inner radius.
            stop = min(360, int(np.pi * lo))
            def peak(z):
                return int(np.argmax(abs(np.fft.rfft(z)[1:stop])) + 1)
            k, l = peak(x), peak(y)
            result = compare_harmonics(x, y, k) if k == l else None
            detail = f"phase error {result[0]:.4f} deg" if result else "no shared dominant mode"
            print(f"  radii {lo}-{hi} modes {k}/{l} {detail}")


if __name__ == "__main__":
    main()
