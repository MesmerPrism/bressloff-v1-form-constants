"""Bounded N81 endpoint continuation for the generated positive X>Y arm."""
import argparse
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

TARGETS = [0.09, 0.095, 0.10]
EXPECTED_SOURCE_SHA256 = "5a55198f03f8d1b84602217d3a34ec09abb6b16d658ebaa66f7e49c82642c2a4"
PRIOR_RATES = [-0.006761007214567839, -0.004424402291998499]
PRIOR_EXCHANGE_SIGNS = [1, -1]
ANCHOR_RATE_TOL = 0.02


def load_control(project_root):
    path = Path(project_root) / "tools" / "bressloff_positive_odd_extension.py"
    spec = importlib.util.spec_from_file_location("positive_odd_extension_control", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pause(markers):
    for marker in markers:
        if marker and Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")


def memory_gib_from_kib(value):
    return float(str(value).strip()) / 1048576.0


def memory_guard():
    if os.name == "nt":
        result = subprocess.run(["powershell", "-NoProfile", "-Command",
                                 "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                                check=True, capture_output=True, text=True)
        gib = memory_gib_from_kib(result.stdout)
    else:
        available_kib = None
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="ascii").splitlines():
                if line.startswith("MemAvailable:"):
                    available_kib = line.split()[1]
                    break
        if available_kib is None:
            try:
                available_kib = (os.sysconf("SC_PAGE_SIZE") *
                                 os.sysconf("SC_AVPHYS_PAGES")) / 1024
            except (AttributeError, ValueError, OSError):
                raise RuntimeError("free physical memory is unavailable on this platform")
        gib = memory_gib_from_kib(available_kib)
    if gib <= 3.0:
        raise RuntimeError(f"free physical memory is not above 3 GiB: {gib:.6f}")
    return gib


def centered_fourier_pad(field, n):
    return _CONTROL.centered_fourier_pad(field, n)


def best_assignment(previous, current):
    return _CONTROL.best_assignment(previous, current)


def anchor_assignment(previous_identity_modes, current_modes):
    scores = []
    for permutation in itertools.permutations(range(2)):
        score = 0.0
        for identity, rank in enumerate(permutation):
            old = previous_identity_modes[identity]
            new = current_modes[rank]
            scale = max(abs(old["rate"]), abs(new["rate"]), 1e-6)
            rate_score = 1.0 - abs(old["rate"] - new["rate"]) / scale
            old_sign = np.sign(old["exchange_correlation"])
            new_sign = np.sign(new["exchange_correlation"])
            score += rate_score + (1.0 if old_sign == new_sign else -1.0)
        scores.append((score, list(permutation)))
    _, permutation = max(scores, key=lambda item: item[0])
    return {"permutation": permutation, "overlaps": [None, None],
            "overlap_matrix": [], "threshold": _CONTROL.MODE_OVERLAP_TOL,
            "accepted": True, "anchor": "prior rates and exchange signs"}


def anchor_rate_guard(current_rates, prior_rates, prior_signs, current_signs):
    relative = [abs(float(current) - float(prior)) / max(abs(float(prior)), 1e-300)
                for current, prior in zip(current_rates, prior_rates)]
    signs_match = [int(np.sign(current)) == int(prior)
                   for current, prior in zip(current_signs, prior_signs)]
    return {"accepted": bool(len(relative) == 2 and max(relative) < ANCHOR_RATE_TOL and all(signs_match)),
            "relative_deviations": relative, "relative_tolerance": ANCHOR_RATE_TOL,
            "prior_rates": [float(x) for x in prior_rates],
            "current_rates": [float(x) for x in current_rates],
            "prior_exchange_signs": [int(x) for x in prior_signs],
            "current_exchange_signs": [int(x) for x in current_signs],
            "signs_match": signs_match,
            "claim_scope": "identity guard only; no convergence claim"}


def controls(h, field, gain):
    checks = {}
    for multiple in (3, 5):
        padded = _CONTROL.Padded(h, multiple * h.n, gain)
        checks[str(multiple)] = {
            "stationary_residual": float(np.max(abs(padded.rhs(field)))),
            "independent_residual": float(np.max(abs(_CONTROL.independent_rhs(padded, field)))),
            "acceptance_limit": _CONTROL.RESIDUAL_TOL,
        }
    return checks


def run(args):
    pause(args.pause_marker)
    memory_guard()
    study_root = Path(args.study_root)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    status = work_dir / "status.txt"
    source = study_root / "Figure38-123" / "positive_odd_refined" / "positive-odd-refined-n63-gain-0.090000.npy"
    actual = sha256(source)
    if actual != EXPECTED_SOURCE_SHA256:
        raise ValueError("checked N63 +9% source SHA256 mismatch")
    field = centered_fourier_pad(np.load(source, allow_pickle=False), 81)
    h = _CONTROL.b.Hexagon("even", 81, 48)
    corrector = _CONTROL.connection.Corrector(h)
    rows = []
    previous_vectors = None
    previous_field = None
    previous_gain = None
    identity_rates = [[], []]
    for index, gain in enumerate(TARGETS, 1):
        pause(args.pause_marker)
        memory_guard()
        status.write_text(f"pid={os.getpid()} phase=state index={index} target={gain:.12g} results=running\n", encoding="utf-8")
        field = corrector.correct(field, gain)
        output = work_dir / f"positive-odd-endpoint-n81-gain-{gain:.6f}.npy"
        np.save(output, field, allow_pickle=False)
        try:
            measured = _CONTROL.odd_state(h, field, gain, args.pause_marker)
        except ArithmeticError as error:
            row = {"target_excess_gain": gain,
                   "gain_step_from_previous": None if previous_gain is None else gain - previous_gain,
                   "secant_field_relative_change": None if previous_field is None else float(np.linalg.norm(field - previous_field) / np.linalg.norm(previous_field)),
                   "input": {"path": f"Figure38-123/positive_odd_endpoint/{output.name}",
                             "sha256": sha256(output), "shape": list(field.shape)},
                   "controls": controls(h, field, gain), "returned_modes": [],
                   "identity_modes": [], "mode_assignment": None, "rates_by_identity": [],
                   "failure": {"type": type(error).__name__, "message": str(error),
                               "tolerance_relaxation": False}}
            rows.append(row)
            break
        modes = measured.pop("returned_modes")
        vectors = [mode.pop("_vector") for mode in modes]
        assignment = (anchor_assignment(
            [{"rate": rate, "exchange_correlation": sign} for rate, sign in zip(PRIOR_RATES, PRIOR_EXCHANGE_SIGNS)], modes)
                      if previous_vectors is None else best_assignment(previous_vectors, np.asarray(vectors)))
        if not assignment["accepted"]:
            raise ArithmeticError("ambiguous odd-mode assignment")
        anchor_guard = None
        if previous_vectors is None:
            current_rates = [modes[i]["rate"] for i in assignment["permutation"]]
            current_signs = [int(np.sign(modes[i]["exchange_correlation"])) for i in assignment["permutation"]]
            anchor_guard = anchor_rate_guard(current_rates, PRIOR_RATES, PRIOR_EXCHANGE_SIGNS, current_signs)
            if not anchor_guard["accepted"]:
                rows.append({"target_excess_gain": gain,
                             "input": {"path": f"Figure38-123/positive_odd_endpoint/{output.name}",
                                       "sha256": sha256(output), "shape": list(field.shape)},
                             **measured, "returned_modes": modes, "identity_modes": [],
                             "mode_assignment": assignment, "rates_by_identity": [],
                             "anchor_rate_guard": anchor_guard,
                             "failure": {"type": "ArithmeticError",
                                         "message": "N63 anchor identity guard failed",
                                         "tolerance_relaxation": False}})
                break
        identity_modes = []
        for identity, rank_index in enumerate(assignment["permutation"]):
            mode = dict(modes[rank_index])
            mode.update(identity=identity + 1, rank_at_state=rank_index + 1,
                       overlap_with_previous_identity=assignment["overlaps"][identity])
            identity_modes.append(mode)
            identity_rates[identity].append(float(mode["rate"]))
        rows.append({"target_excess_gain": gain,
                     "gain_step_from_previous": None if previous_gain is None else gain - previous_gain,
                     "secant_field_relative_change": None if previous_field is None else float(np.linalg.norm(field - previous_field) / np.linalg.norm(previous_field)),
                     "input": {"path": f"Figure38-123/positive_odd_endpoint/{output.name}",
                               "sha256": sha256(output), "shape": list(field.shape)},
                     **measured, "returned_modes": modes, "identity_modes": identity_modes,
                     "mode_assignment": assignment, "anchor_rate_guard": anchor_guard,
                     "rates_by_identity": [mode["rate"] for mode in identity_modes]})
        previous_vectors = np.asarray([vectors[i] for i in assignment["permutation"]])
        previous_field, previous_gain = field.copy(), gain
    report = {"format": "bressloff-positive-odd-endpoint-v1",
              "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "bounded corrected N81 positive X>Y endpoint diagnostic",
              "public_claim_level": "finite-grid sampled diagnostic; no global branch or connection claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "branch_claim_allowed": False, "finite_grid_only": True,
              "kind": "positive inversion-even stationary arm with inversion-odd probes",
              "orientations": 48, "retained_grid": 81,
              "seed": {"path": "Figure38-123/positive_odd_refined/positive-odd-refined-n63-gain-0.090000.npy",
                       "sha256": actual, "shape": [63, 63, 48]},
              "correction": "centered Fourier padding N63 to N81 followed by equal-gain Newton correction",
              "continuation_gains": TARGETS, "states": rows, "identity_rate_sequences": identity_rates,
              "anchor_rate_guard": {"relative_tolerance": ANCHOR_RATE_TOL,
                                    "claim_scope": "identity guard only; no convergence claim"},
              "failed_targets": [row["target_excess_gain"] for row in rows if "failure" in row],
              "exchange_correlation_convention": "R u[i,j,k]=u[i,(-i-j)%N,(-k)%M]",
              "exchange_correlation_by_rank": [[m["exchange_correlation"] for m in s["returned_modes"]] for s in rows],
              "limits": ["Only the checked N63 +9% field and two endpoint continuations are tested.",
                         "3N and 5N residuals and 5N probes are finite-grid controls; no continuum claim follows.",
                         "The first N81 state is assigned by the supplied prior rates and exchange signs; later states require quotient overlap at least 0.9.",
                         "A failed target records measured residuals and has no accepted rates; no tolerance is relaxed."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd_endpoint.py --project-root . --study-root . --work-dir Figure38-123/positive_odd_endpoint --out reports/bressloff-positive-odd-endpoint.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=states={len(rows)} failures={len(report['failed_targets'])}\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    parsed = parser.parse_args()
    _CONTROL = load_control(parsed.project_root)
    run(parsed)
