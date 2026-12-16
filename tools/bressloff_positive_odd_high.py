"""Bounded N45/M48 positive odd-spectrum continuation from the checked 6% state."""
import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

TARGET_GAINS = [0.06, 0.07, 0.08, 0.09, 0.10]
DEFAULT_WORK_DIR = "Figure38-123/positive_odd_high"
DEFAULT_OUT = "reports/bressloff-positive-odd-high.json"
RESIDUAL_TOL = 1e-12
QUOTIENT_TOL = 1e-10
MEMORY_FLOOR_GIB = 2.0


def accepted_controls(controls):
    return (set(controls) == {"3", "5"} and
            all(0 <= float(row.get(key, float("inf"))) < RESIDUAL_TOL
                for row in controls.values() for key in ("stationary_residual", "independent_residual")))


def derive_anchor_permutation(source_rates, renewed_rates, source_exchange, renewed_exchange):
    candidates = []
    for permutation in itertools.permutations(range(2)):
        exchange_ok = all(np.sign(source_exchange[i]) == np.sign(renewed_exchange[permutation[i]]) for i in range(2))
        rate_error = sum(abs(float(source_rates[i]) - float(renewed_rates[permutation[i]])) for i in range(2))
        candidates.append((not exchange_ok, rate_error, list(permutation)))
    best = min(candidates)
    if best[0] or not best[1] < 1e-10:
        raise ArithmeticError("6% source/rank exchange identity did not match")
    return best[2]


def failure_record(gain, controls, error=None):
    record = {"gain": float(gain), "controls": controls, "accepted_state": False}
    if error is not None:
        record.update({"type": type(error).__name__, "message": str(error)})
    return record


def free_memory_gib():
    if os.name != "nt":
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1 << 30)
        except (AttributeError, OSError, ValueError):
            return None
    import ctypes
    class State(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("memory_load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("total_page", ctypes.c_uint64), ("available_page", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
                    ("available_extended", ctypes.c_uint64)]
    state = State()
    state.length = ctypes.sizeof(State)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)) == 0:
        return float("nan")
    return state.available / float(1 << 30)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_control():
    try:
        import bressloff_positive_odd_extension as control
    except ImportError as exc:
        raise RuntimeError("run with the project tools directory on PYTHONPATH") from exc
    return control


def pause_and_memory(markers):
    control = load_control()
    control.pause(markers)
    available = free_memory_gib()
    if available is None:
        return float("nan")
    if not np.isfinite(available) or available < MEMORY_FLOOR_GIB:
        raise RuntimeError(f"memory guard stopped run: available_gib={available}")
    return available


def serialise_mode(mode):
    return {key: value for key, value in mode.items() if key != "_vector"}


def run(args):
    markers = [Path(item) for item in args.pause_marker]
    control = load_control()
    pause_and_memory(markers)
    base = Path(args.study_root)
    work = Path(args.work_dir)
    out = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    status = Path(args.status) if args.status else work / "status.txt"
    source = base / "Figure38-123" / "positive_odd_extension" / "positive-odd-n45-gain-0.060000.npy"
    if not source.exists():
        raise FileNotFoundError(source)
    field = np.load(source, allow_pickle=False)
    if field.shape != (45, 45, 48):
        raise ValueError(f"unexpected checked 6% shape: {field.shape}")
    h = control.b.Hexagon("even", 45, 48)
    source_report = Path(control.__file__).parent.parent / "reports" / "bressloff-positive-odd-extension.json"
    source_data = json.loads(source_report.read_text(encoding="utf-8"))
    source_state = source_data["states"][-1]
    if source_state["target_excess_gain"] != TARGET_GAINS[0] or source_state["input"]["sha256"] != sha256(source):
        raise ValueError("checked 6% field provenance mismatch")
    source_rates = source_state["rates_by_identity"]
    source_exchange = [item["exchange_correlation"] for item in source_state["identity_modes"]]
    rows = []
    identity_vectors = None
    identity_rates = [[], []]
    failure = None
    for index, gain in enumerate(TARGET_GAINS):
        available = pause_and_memory(markers)
        try:
            status.write_text(f"pid={os.getpid()} phase=state index={index + 1} target={gain:.12g} results=running memory_gib={available:.3f}\n", encoding="utf-8")
            if gain != 0.06:
                field = control.connection.Corrector(h).correct(field, gain)
            measured = control.odd_state(h, field, gain, markers)
            if not accepted_controls(measured["controls"]):
                raise ArithmeticError("3N/5N residual acceptance failed")
            modes = measured.pop("returned_modes")
            vectors = np.asarray([item.pop("_vector") for item in modes])
            rank_exchange = [item["exchange_correlation"] for item in sorted(modes, key=lambda x: x["rank_by_odd_sector_rate"])]
            if identity_vectors is None:
                anchor_permutation = derive_anchor_permutation(source_rates, [item["rate"] for item in modes], source_exchange, rank_exchange)
                permutation = anchor_permutation
                assignment = {"permutation": permutation, "overlaps": None, "overlap_matrix": None, "anchor": True}
                overlaps = [None, None]
            else:
                assignment = control.best_assignment(identity_vectors, vectors)
                if not assignment["accepted"]:
                    raise ArithmeticError("ambiguous mode assignment")
                permutation = assignment["permutation"]
                overlaps = assignment["overlaps"]
            identity_modes = []
            for identity, rank_index in enumerate(permutation):
                mode = serialise_mode(dict(modes[rank_index]))
                mode.update({"identity": identity + 1, "rank_at_state": rank_index + 1,
                             "overlap_with_previous_identity": overlaps[identity]})
                identity_modes.append(mode)
                identity_rates[identity].append(float(mode["rate"]))
            if any(float(row["full_5n_projected_quotient_eigen_residual"]) >= QUOTIENT_TOL for row in identity_modes):
                raise ArithmeticError("independent 5N quotient residual acceptance failed")
            path = work / f"positive-odd-n45-gain-{gain:.6f}.npy"
            np.save(path, field, allow_pickle=False)
            row = {"target_excess_gain": gain, "gain_step_from_previous": None if not rows else gain - rows[-1]["target_excess_gain"],
                   "input": {"path": f"Figure38-123/positive_odd_high/{path.name}", "sha256": sha256(path), "shape": list(field.shape)},
                   **measured, "returned_modes": [serialise_mode(item) for item in modes],
                   "identity_modes": identity_modes, "mode_assignment": assignment,
                   "rates_by_identity": [float(item["rate"]) for item in identity_modes]}
            rows.append(row)
            identity_vectors = np.asarray([vectors[i] for i in permutation])
        except ArithmeticError as exc:
            controls = {}
            if field is not None:
                for multiple in (3, 5):
                    padded = control.Padded(h, multiple * h.n, gain)
                    controls[str(multiple)] = {"stationary_residual": float(np.max(abs(padded.rhs(field)))), "independent_residual": float(np.max(abs(control.independent_rhs(padded, field))))}
            failure = failure_record(gain, controls, exc)
            failure["completed_states"] = len(rows)
            status.write_text(f"pid={os.getpid()} phase=failed target={gain:.12g} results=states={len(rows)}\n", encoding="utf-8")
            break
    brackets = []
    for identity in range(2):
        for left, right, before, after in zip(identity_rates[identity], identity_rates[identity][1:], rows, rows[1:]):
            overlap = after["identity_modes"][identity]["overlap_with_previous_identity"]
            if control.accepted_bracket(left, right, overlap):
                brackets.append({"identity": identity + 1, "left_gain": before["target_excess_gain"], "right_gain": after["target_excess_gain"], "left_rate": left, "right_rate": right, "tracked_overlap": overlap})
    report = {"format": "bressloff-positive-odd-high-v1", "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001", "implementation_status": "bounded corrected N45/M48 6%-10% odd-sector diagnostic", "public_claim_level": "finite-grid sampled diagnostic; no global branch or connection claim", "rights_status": "generated summary metrics only", "finite_grid_only": True, "retained_grid": 45, "orientations": 48,
              "source": {"path": "Figure38-123/positive_odd_extension/positive-odd-n45-gain-0.060000.npy", "sha256": sha256(source)},
              "guard_metadata": {"pause_markers": ["Figure38-122/PAUSE", "Figure38-123/PAUSE"], "pause_markers_present_at_finish": [marker.exists() for marker in markers], "free_memory_floor_gib": MEMORY_FLOOR_GIB, "threads": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, "stationary_residual_tolerance": RESIDUAL_TOL, "independent_5n_quotient_tolerance": QUOTIENT_TOL},
              "control_sha256": {"tools/bressloff_positive_odd_extension.py": hashlib.sha256(Path(control.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()},
              "calibration_claim_allowed": False, "stability_claim_allowed": False, "anchor_permutation": anchor_permutation if rows else None, "source_rates_by_identity_at_6_percent": source_rates,
              "continuation_gains": TARGET_GAINS, "states": rows, "identity_rate_sequences": identity_rates, "real_rate_sign_change_brackets": brackets,
              "exchange_correlation_by_rank": [[item["exchange_correlation"] for item in sorted(row["identity_modes"], key=lambda x: x["rank_at_state"])] for row in rows],
              "failure": failure, "conclusion": "Bounded continuation completed without a sign bracket." if failure is None and not brackets else ("Bounded continuation stopped with a recorded failure." if failure else "A finite sampled identity-tracked sign bracket was found; this does not establish a branch."),
              "reproducible_cli": "python tools/bressloff_positive_odd_high.py --study-root . --work-dir Figure38-123/positive_odd_high --out reports/bressloff-positive-odd-high.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if failure is None:
        status.write_text(f"pid={os.getpid()} phase=complete iterations={len(rows)} results=states={len(rows)} brackets={len(brackets)}\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--status", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())
