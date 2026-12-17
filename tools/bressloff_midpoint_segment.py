"""Five-point Figure 38 midpoint segment consistency driver."""
import argparse, ctypes, hashlib, json, os, sys
from pathlib import Path
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
from scipy.signal import resample

LOW_GAIN, HIGH_GAIN = .01032, .012701731547346086
N, M, MAX_NEWTON = 45, 72, 10
SOURCE_HASH = "6319ce011319dc0d64b7b64a550d35de75198d7fd0a9cb0a4d19bbec5dd62505"
TARGET_HASH = "013ccb60008f768dbb519749cfd1f6fd279e258b45177514ff0f3a51bebb66c3"
DISTANCE_TOL, RESIDUAL_TOL, GAUGE_TOL = 1e-10, 1e-13, 1e-13

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

def check_pause(markers):
    present = [str(Path(p)) for p in markers if Path(p).exists()]
    if present: raise RuntimeError("pause marker present: " + ", ".join(present))

def available_memory_mib():
    if sys.platform == "win32":
        class State(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                        ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                        ("extended", ctypes.c_ulonglong)]
        value = State()
        value.length = ctypes.sizeof(State)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            return value.available / (1024 * 1024)
        raise RuntimeError("could not query available memory on Windows")
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", encoding="ascii") as stream:
                for line in stream:
                    if line.startswith("MemAvailable:"):
                        return float(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            pass
        raise RuntimeError("could not query MemAvailable on Linux")
    raise RuntimeError(f"unsupported platform for memory query: {sys.platform}")

def memory_guard(minimum_mib, label):
    available = available_memory_mib()
    if available < minimum_mib: raise MemoryError(f"{label}: {available:.1f} MiB < {minimum_mib} MiB")
    return float(available)

def gain_schedule(low=LOW_GAIN, high=HIGH_GAIN, count=5):
    if count != 5 or not low < high: raise ValueError("requires five increasing gains")
    gains = tuple(float(x) for x in np.linspace(low, high, count))
    if not all(a < b for a, b in zip(gains, gains[1:])): raise ValueError("gain ordering failed")
    return gains

def canonical(path): return Path(path).as_posix()

def load_checked(path, expected_hash, shape):
    actual = sha256(path)
    if actual != expected_hash: raise ValueError(f"hash mismatch: {actual} != {expected_hash}")
    field = np.load(path, allow_pickle=False)
    if field.shape != shape or field.dtype != np.float64 or not np.isfinite(field).all():
        raise ValueError(f"invalid field {path}: {field.shape} {field.dtype}")
    return field

def periodic_angular_transfer(field, target_m):
    result = np.asarray(resample(field, target_m, axis=2), dtype=np.float64)
    if result.shape != (N, N, target_m) or not np.isfinite(result).all(): raise ValueError("bad transfer")
    return result

def translation_gauge_residual(initial, corrected, odd_compare):
    translations = odd_compare.switch._translations(initial)
    basis, _ = np.linalg.qr(translations)
    basis = basis[:, :2]
    return float(np.max(np.abs(basis.T @ (corrected.ravel() - initial.ravel()))))

def _write_exclusive(path, data, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "xb" if binary else "x"
    with path.open(mode) as stream:
        if binary: np.save(stream, data, allow_pickle=False)
        else: stream.write(json.dumps(data, indent=2) + "\n")

def _checkpoint_paths(directory, direction, index):
    stem = Path(directory) / f"{direction}-{index:02d}"
    return stem.with_suffix(".npy"), stem.with_suffix(".json")

def _load_checkpoint(directory, direction, index, expected, shape):
    field_path, meta_path = _checkpoint_paths(directory, direction, index)
    if not field_path.exists() and not meta_path.exists(): return None
    if not field_path.exists() or not meta_path.exists(): raise ValueError("incomplete checkpoint pair")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, value in expected.items():
        if meta.get(key) != value: raise ValueError(f"checkpoint provenance mismatch: {key}")
    field = load_checked(field_path, meta.get("field_sha256", ""), shape)
    if meta.get("field_sha256") != sha256(field_path): raise ValueError("checkpoint hash mismatch")
    return field, meta

def _save_checkpoint(directory, direction, index, field, metadata):
    field_path, meta_path = _checkpoint_paths(directory, direction, index)
    _write_exclusive(field_path, field, binary=True)
    metadata = dict(metadata, field_sha256=sha256(field_path), field_shape=list(field.shape), field_dtype=str(field.dtype))
    _write_exclusive(meta_path, metadata)
    return metadata

def _resume_prefix(directory, direction, ordered_gains, provenance, shape, resume):
    prefix, records = [], []
    for index, gain in enumerate(ordered_gains):
        expected = dict(provenance, direction=direction, index=index, gain=float(gain),
                        parent_field_sha256=(records[-1]["field_sha256"] if records else provenance.get("seed_field_sha256")))
        found = _load_checkpoint(directory, direction, index, expected, shape)
        if found is None:
            if resume and any(_checkpoint_paths(directory, direction, later)[0].exists() or
                              _checkpoint_paths(directory, direction, later)[1].exists()
                              for later in range(index + 1, len(ordered_gains))):
                raise ValueError("non-contiguous checkpoint prefix")
            break
        if not resume: raise FileExistsError(_checkpoint_paths(directory, direction, index)[0])
        field, meta = found
        prefix.append(field)
        records.append(meta)
    return prefix, records

def _strict_metrics(metrics):
    memory_guard(3072, "residual/solver boundary")
    residuals = [metrics[f"residual_{k}n"] for k in (3,5,7)]
    residuals += [metrics[f"independent_residual_{k}n"] for k in (3,5,7)]
    if not all(np.isfinite(x) and x < RESIDUAL_TOL for x in residuals): raise ArithmeticError("residual guard failed")
    if not np.isfinite(metrics["translation_gauge_residual"]) or metrics["translation_gauge_residual"] >= GAUGE_TOL:
        raise ArithmeticError("gauge guard failed")

def metrics(h, field, gain, padded, independent_rhs, odd_compare, gauge):
    amps = odd_compare.amplitudes(h, field)
    result = {"gain": float(gain), "amplitudes_complex": [[float(v.real), float(v.imag)] for v in amps],
              "amplitude_magnitudes": [float(abs(v)) for v in amps], "invariant_phase": float(np.angle(np.prod(amps))),
              "rms": float(np.sqrt(np.mean(field * field))), "translation_gauge_residual": float(gauge)}
    for k in (3,5,7):
        op = padded(h, k * h.n, gain)
        result[f"residual_{k}n"] = float(np.max(np.abs(op.rhs(field))))
        result[f"independent_residual_{k}n"] = float(np.max(np.abs(independent_rhs(op, field))))
    _strict_metrics(result)
    return result

def trace_fields(seed, gains, direction, correct, checkpoint_dir, provenance, pause, resume=False, measure=None):
    ordered = gains if direction == "ascending" else tuple(reversed(gains))
    fields, records = [], []
    prefix, prior = _resume_prefix(checkpoint_dir, direction, ordered, provenance, seed.shape, resume)
    fields.extend(prefix)
    records.extend(prior)
    if measure is not None:
        for field, record in zip(fields, records):
            if record.get("metrics") != measure(field, record["gain"], record.get("translation_gauge_residual", 0.0)):
                raise ValueError("checkpoint metrics mismatch")
    field = fields[-1] if fields else seed
    for index in range(len(fields), len(ordered)):
        memory_guard(4096, "step boundary")
        gain = ordered[index]
        parent_hash = records[-1]["field_sha256"] if records else provenance["seed_field_sha256"]
        predictor = field.copy() if index == 0 else field * np.sqrt(gain / ordered[index-1])
        result = correct(predictor, gain)
        if result.get("status") not in ("converged", "converged_relaxed"): raise ArithmeticError("corrector failed")
        field = result["field"]
        codes = result.get("gmres_codes", [])
        if any(int(code) != 0 for code in codes): raise ArithmeticError("unsuccessful GMRES code")
        record = {"direction": direction, "index": index, "gain": float(gain), "parent_field_sha256": parent_hash,
                  "status": result["status"], "iteration_count": int(result.get("iterations", 0)),
                  "successful_gmres_steps": int(sum(int(code) == 0 for code in codes)),
                  "gmres_codes": [int(code) for code in codes],
                  "predictor_relative_l2": float(np.linalg.norm(field-predictor)/max(np.linalg.norm(predictor), np.finfo(float).tiny)),
                  "step_relative_l2": float(np.linalg.norm(field-(fields[-1] if fields else seed))/max(np.linalg.norm(fields[-1] if fields else seed), np.finfo(float).tiny)),
                  "translation_gauge_residual": float(result["translation_gauge_residual"])}
        if record["translation_gauge_residual"] >= GAUGE_TOL: raise ArithmeticError("gauge guard failed")
        if measure is not None: record["metrics"] = measure(field, gain, record["translation_gauge_residual"])
        record = _save_checkpoint(checkpoint_dir, direction, index, field, dict(provenance, **record))
        fields.append(field.copy())
        records.append(record)
        check_pause(pause)
    return fields, records

def validate_source_row(repo_root):
    report = json.loads((Path(repo_root) / "reports" / "bressloff-connection.json").read_text(encoding="utf-8"))
    rows = [row["reverse_45"] for row in report["high"] if abs(float(row["excess"])-HIGH_GAIN) < 1e-15]
    if len(rows) != 1: raise ValueError("source row at e0 is not unique")
    row = rows[0]
    for key in ("excess", "x", "y", "z", "yz_sign", "residual", "independent"):
        if key not in row or not np.isfinite(float(row[key])): raise ValueError("incomplete source triad/residual row")
    if row["residual"] >= 2e-12 or row["independent"] >= 2e-12: raise ValueError("source row residual guard failed")
    return row

def run(args):
    memory_guard(4608, "startup preflight")
    check_pause(args.pause)
    study, repo = Path(args.study_root).resolve(), Path(args.repo_root).resolve()
    source_path = study / "Figure38-connection" / "reverse-45-13.npy"
    target_path = study / "Figure38-125" / "midpoint_extension" / "unaligned-24.npy"
    source = load_checked(source_path, SOURCE_HASH, (N, N, 48))
    target = load_checked(target_path, TARGET_HASH, (N, N, M))
    source_row = validate_source_row(repo)
    sys.path.insert(0, str(repo / "tools"))
    import bressloff_branch_angular as branch_angular
    import bressloff_odd_compare as odd_compare
    from bressloff_oversample import Padded, independent_rhs
    h = branch_angular.angular_hexagon(N, M)
    directory = (study / args.checkpoint_dir).resolve() if not args.checkpoint_dir.is_absolute() else args.checkpoint_dir.resolve()
    if study not in directory.parents: raise ValueError("checkpoint-dir must be under study-root")
    directory.mkdir(parents=True, exist_ok=True)
    gains = gain_schedule()
    transferred = periodic_angular_transfer(source, M)
    source_meta = {
        "kind": "source-corrected",
        "source_sha256": SOURCE_HASH,
        "source_row": source_row,
        "source_shape": [N, N, 48],
        "source_dtype": "float64",
        "transfer_shape": [N, N, M],
        "gain": HIGH_GAIN,
    }
    source_np = directory / "source-e0.npy"
    source_json = directory / "source-e0.json"
    if args.resume and source_np.exists() and source_json.exists():
        source_record = json.loads(source_json.read_text(encoding="utf-8"))
        required_source = {
            "source_sha256": SOURCE_HASH,
            "source_row": source_row,
            "source_shape": [N, N, 48],
            "source_dtype": "float64",
            "transfer_shape": [N, N, M],
            "gain": HIGH_GAIN,
        }
        if any(source_record.get(key) != value for key, value in required_source.items()):
            raise ValueError("source checkpoint provenance mismatch")
        corrected = load_checked(source_np, source_record.get("field_sha256", ""), (N,N,M))
        actual_gauge = translation_gauge_residual(transferred, corrected, odd_compare)
        stored_gauge = float(source_record.get("translation_gauge_residual", float("nan")))
        if not np.isfinite(stored_gauge) or abs(actual_gauge - stored_gauge) > GAUGE_TOL:
            raise ValueError("source checkpoint gauge mismatch")
        source_metrics = source_record.get("metrics")
        if source_metrics is None: raise ValueError("source checkpoint lacks metrics")
        recomputed_metrics = metrics(h, corrected, HIGH_GAIN, Padded, independent_rhs, odd_compare, actual_gauge)
        if source_metrics != recomputed_metrics:
            raise ValueError("source checkpoint metrics mismatch")
    elif args.resume and source_np.exists() != source_json.exists(): raise ValueError("incomplete source checkpoint")
    elif args.resume: corrected = None
    else: corrected = None
    if corrected is None:
        result = odd_compare.fixed_gain_correct(h, transferred, HIGH_GAIN, max_newton=MAX_NEWTON)
        if result["status"] not in ("converged", "converged_relaxed"): raise ArithmeticError("source correction failed")
        if any(int(c) != 0 for c in result.get("gmres_codes", [])): raise ArithmeticError("source GMRES failed")
        corrected = result["field"]
        actual_gauge = translation_gauge_residual(transferred, corrected, odd_compare)
        if abs(actual_gauge - float(result["translation_gauge_residual"])) > GAUGE_TOL:
            raise ArithmeticError("source gauge computation mismatch")
        source_metrics = metrics(h, corrected, HIGH_GAIN, Padded, independent_rhs, odd_compare, actual_gauge)
        source_meta.update({"translation_gauge_residual": actual_gauge, "metrics": source_metrics})
        _write_exclusive(source_np, corrected, binary=True)
        source_record = dict(
            source_meta,
            field_sha256=sha256(source_np),
            field_shape=[N, N, M],
            field_dtype="float64",
            iteration_count=int(result["iterations"]),
            successful_gmres_steps=int(sum(int(c) == 0 for c in result.get("gmres_codes", []))),
            gmres_codes=[int(c) for c in result.get("gmres_codes", [])],
        )
        _write_exclusive(source_json, source_record)
    check_pause(args.pause)
    a_prov = {"study_format":"bressloff-midpoint-segment-v2", "source_sha256":TARGET_HASH, "seed_field_sha256":TARGET_HASH, "target_gain":LOW_GAIN}
    b_prov = {"study_format":"bressloff-midpoint-segment-v2", "source_sha256":SOURCE_HASH, "seed_field_sha256":sha256(source_np), "target_gain":HIGH_GAIN}
    def correct(field, gain): return odd_compare.fixed_gain_correct(h, field, gain, max_newton=MAX_NEWTON)
    def measure(field, gain, gauge): return metrics(h, field, gain, Padded, independent_rhs, odd_compare, gauge)
    a_fields, a_records = trace_fields(target, gains, "ascending", correct, directory, a_prov, args.pause, args.resume, measure)
    b_fields, b_records = trace_fields(corrected, gains, "descending", correct, directory, b_prov, args.pause, args.resume, measure)
    b_fields, b_records = list(reversed(b_fields)), list(reversed(b_records))
    matched = []
    for index, gain in enumerate(gains):
        check_pause(args.pause)
        memory_guard(4096, "match boundary")
        am = a_records[index]["metrics"]
        bm = b_records[index]["metrics"]
        distance = odd_compare.optimized_distance(a_fields[index], b_fields[index], h)
        if not distance["success"] or not np.isfinite(distance["relative_distance"]) or distance["relative_distance"] >= DISTANCE_TOL: raise ArithmeticError("distance guard failed")
        matched.append({"index":index,"gain":gain,"end_a_metrics":am,"end_b_metrics":bm,"assignment_aligned":True,**distance})
    report={"format":"bressloff-midpoint-segment-v2","model_family":"bressloff_orientation_hypercolumn","source_key":"bressloff-2001","implementation_status":"five-point midpoint segment consistency","public_claim_level":"finite sampled consistency only","rights_status":"generated code and study data only","stability_claim_allowed":False,"calibration_claim_allowed":False,"parameters":{"n":N,"m":M,"gains":list(gains),"max_newton":MAX_NEWTON,"residual_tolerance":RESIDUAL_TOL,"gauge_tolerance":GAUGE_TOL,"distance_tolerance":DISTANCE_TOL,"threads":1},"inputs":{"end_a":{"path":"Figure38-125/midpoint_extension/unaligned-24.npy","sha256":TARGET_HASH},"end_b":{"path":"Figure38-connection/reverse-45-13.npy","sha256":SOURCE_HASH}},"source_row":source_row,"initial_corrected_source":{"gain":HIGH_GAIN,"metrics":source_metrics,"translation_gauge_residual":source_metrics["translation_gauge_residual"]},"end_a_trace":a_records,"end_b_trace":b_records,"matched_gain_comparisons":matched,"claims":{"consistency":True,"continuity":False,"crossing":False,"stability":False},"reproducible_cli":"python tools/bressloff_midpoint_segment.py --repo-root . --study-root . --out reports/bressloff-midpoint-segment.json --checkpoint-dir Figure38-125/midpoint_segment --pause Figure38-123/PAUSE Figure38-124/PAUSE Figure38-125/PAUSE"}
    out = args.out if args.out.is_absolute() else study / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    check_pause(args.pause)
    print(json.dumps(run(args)["claims"], indent=2))
if __name__ == "__main__": main()
