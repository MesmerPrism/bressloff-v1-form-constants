"""N63 spatial refinement of the generated positive inversion-odd diagnostic."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np

TARGETS = [0.06, 0.07, 0.08, 0.09, 0.10]
EXPECTED_SOURCE_SHA256 = "f3add75f081fa64dd0b51aec2f2dc352810a5510caf80fc0098b4b4afb0a5572"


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


def memory_guard():
    if os.name == "nt":
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_extended", ctypes.c_ulonglong)]
        status = Status()
        status.length = ctypes.sizeof(Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise RuntimeError("could not read available memory")
        available = status.avail_phys / (1024 ** 3)
    else:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        available = pages * page_size / (1024 ** 3)
    if available < 2.5:
        raise RuntimeError(f"available memory below 2.5 GiB: {available:.3f}")


def centered_fourier_pad(field, n):
    control = _CONTROL
    return control.centered_fourier_pad(field, n)


def best_assignment(previous, current):
    return _CONTROL.best_assignment(previous, current)


def anchor_assignment(previous_identity_modes, current_modes, prior_target_excess_gain=0.06):
    """Assign +6% to prior identities using both prior rates and exchange signs."""
    import itertools
    prior = previous_identity_modes
    scores = []
    for permutation in itertools.permutations(range(2)):
        score = 0.0
        rate_errors = []
        sign_matches = []
        for identity, rank in enumerate(permutation):
            old = prior[identity]
            new = current_modes[rank]
            rate_error = abs(new["rate"] - old["rate"]) / max(abs(old["rate"]), 1e-300)
            sign_match = bool(np.sign(old["exchange_correlation"]) != 0 and
                              np.sign(old["exchange_correlation"]) == np.sign(new["exchange_correlation"]))
            rate_errors.append(float(rate_error))
            sign_matches.append(sign_match)
            rate_score = 1.0 - rate_error
            exchange_score = 1.0 if sign_match else -1.0
            score += rate_score + exchange_score
        scores.append((score, list(permutation), rate_errors, sign_matches))
    valid = [item for item in scores if max(item[2]) <= 0.01 and all(item[3])]
    if not valid:
        raise ValueError("6% identity anchor lacks sign and 1% rate agreement")
    _, permutation, rate_errors, sign_matches = max(valid, key=lambda item: item[0])
    overlaps = [None, None]
    return {"permutation": permutation, "overlaps": overlaps,
            "overlap_matrix": [], "threshold": _CONTROL.MODE_OVERLAP_TOL,
            "accepted": True, "anchor": "prior report states[-1] at 6% rates_by_identity and exchange correlations",
            "prior_target_excess_gain": float(prior_target_excess_gain),
            "rate_relative_errors": rate_errors, "rate_relative_error_limit": 0.01,
            "exchange_sign_matches": sign_matches}


def failed_controls(h, field, gain):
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
    project_root = Path(args.project_root)
    study_root = Path(args.study_root)
    output_dir = Path(args.work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    status = output_dir / "status.txt"
    source = study_root / "Figure38-123" / "positive_odd_extension" / "positive-odd-n45-gain-0.060000.npy"
    source_sha = sha256(source)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise ValueError("checked 6% source SHA256 mismatch")
    field = centered_fourier_pad(np.load(source, allow_pickle=False), 63)
    h = _CONTROL.b.Hexagon("even", 63, 48)
    corrector = _CONTROL.connection.Corrector(h)
    prior_report = json.loads((project_root / "reports" / "bressloff-positive-odd-extension.json").read_text(encoding="utf-8"))
    prior_state = prior_report["states"][-1]
    if prior_state["input"]["sha256"] != source_sha:
        raise ValueError("the prior report and the N45 field do not match")
    if prior_state["target_excess_gain"] != 0.06:
        raise ValueError("prior report states[-1] is not the required +6% state")
    prior_identity_modes = prior_state["identity_modes"]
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
        output = output_dir / f"positive-odd-refined-n63-gain-{gain:.6f}.npy"
        np.save(output, field, allow_pickle=False)
        try:
            measured = _CONTROL.odd_state(h, field, gain, args.pause_marker)
        except ArithmeticError as error:
            row = {"target_excess_gain": gain,
                   "gain_step_from_previous": None if previous_gain is None else gain - previous_gain,
                   "secant_field_relative_change": None if previous_field is None else float(np.linalg.norm(field - previous_field) / np.linalg.norm(previous_field)),
                   "input": {"path": f"Figure38-123/positive_odd_refined/{output.name}",
                             "sha256": sha256(output), "shape": list(field.shape)},
                   "controls": failed_controls(h, field, gain), "returned_modes": [],
                   "identity_modes": [], "mode_assignment": None, "rates_by_identity": [],
                   "failure": {"type": type(error).__name__, "message": str(error),
                               "tolerance_relaxation": False}}
            rows.append(row)
            break
        modes = measured.pop("returned_modes")
        vectors = [mode.pop("_vector") for mode in modes]
        if previous_vectors is None:
            assignment = anchor_assignment(prior_identity_modes, modes, prior_state["target_excess_gain"])
        else:
            assignment = best_assignment(previous_vectors, np.asarray(vectors))
        if not assignment["accepted"]:
            raise ArithmeticError("ambiguous odd-mode assignment")
        identity_modes = []
        for identity, rank_index in enumerate(assignment["permutation"]):
            mode = dict(modes[rank_index])
            mode.update(identity=identity + 1, rank_at_state=rank_index + 1,
                       overlap_with_previous_identity=assignment["overlaps"][identity])
            identity_modes.append(mode)
            identity_rates[identity].append(float(mode["rate"]))
        row = {"target_excess_gain": gain,
               "gain_step_from_previous": None if previous_gain is None else gain - previous_gain,
               "secant_field_relative_change": None if previous_field is None else float(np.linalg.norm(field - previous_field) / np.linalg.norm(previous_field)),
               "input": {"path": f"Figure38-123/positive_odd_refined/{output.name}",
                         "sha256": sha256(output), "shape": list(field.shape)},
               **measured, "returned_modes": modes, "identity_modes": identity_modes,
               "mode_assignment": assignment,
               "rates_by_identity": [mode["rate"] for mode in identity_modes]}
        rows.append(row)
        previous_vectors = np.asarray([vectors[i] for i in assignment["permutation"]])
        previous_field, previous_gain = field.copy(), gain
    report = {"format": "bressloff-positive-odd-refined-v1",
              "model_family": "bressloff_orientation_hypercolumn", "source_key": "bressloff-2001",
              "implementation_status": "bounded corrected N63 spatial-refinement diagnostic",
              "public_claim_level": "finite-grid sampled diagnostic; no global branch or connection claim",
              "rights_status": "generated summary metrics only", "calibration_claim_allowed": False,
              "stability_claim_allowed": False, "branch_claim_allowed": False, "finite_grid_only": True,
              "kind": "positive inversion-even stationary arm with inversion-odd probes",
              "orientations": 48, "retained_grid": 63,
              "seed": {"path": "Figure38-123/positive_odd_extension/positive-odd-n45-gain-0.060000.npy", "sha256": source_sha, "shape": [45, 45, 48]},
              "correction": "Fourier padding N45 to N63 followed by equal-gain Newton correction",
              "continuation_gains": TARGETS, "states": rows, "identity_rate_sequences": identity_rates,
              "failed_targets": [row["target_excess_gain"] for row in rows if "failure" in row],
              "exchange_correlation_convention": "R u[i,j,k]=u[i,(-i-j)%N,(-k)%M]",
              "exchange_correlation_by_rank": [[m["exchange_correlation"] for m in s["returned_modes"]] for s in rows],
              "limits": ["Only the checked 6% N45 field and five corrected N63 target gains are tested.",
                         "3N and 5N residuals and 5N probes are finite-grid controls; no continuum claim follows.",
                         "The two returned odd modes are tracked by the prior rate/exchange anchor at 6% and maximum-sum quotient overlap thereafter.",
                         "No interpolation or root refinement is performed."],
              "reproducible_cli": "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd_refined.py --project-root . --study-root . --work-dir Figure38-123/positive_odd_refined --out reports/bressloff-positive-odd-refined.json --pause-marker Figure38-122/PAUSE --pause-marker Figure38-123/PAUSE"}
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
