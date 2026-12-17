"""Figure 38 positive-arm N81 bandwidth sensitivity with 5N/7N controls."""
import argparse
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
from pathlib import Path

TARGET_GAINS = (0.09, 0.095, 0.10)
RETAINED_N = 81
ANGULAR_M = 48
RESPONSE_MULTIPLES = (3, 5, 7)
SEED_SHA256 = "2a766f510d9356b7ac05a824e4dd91ad7276bf94a0fc283a427a0ea7e89b98e0"
RESIDUAL_TOL = 1e-12
QUOTIENT_TOL = 1e-10
OVERLAP_TOL = 0.9
CLI_ONLINE = "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd_bandwidth.py --study-root . --project-root . --work-dir Figure38-124/positive_odd_bandwidth --out reports/bressloff-positive-odd-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE"
CLI_REPLAY = "$env:OPENBLAS_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; python tools/bressloff_positive_odd_bandwidth.py --study-root . --project-root . --from-checkpoints --work-dir Figure38-124/positive_odd_bandwidth --out reports/bressloff-positive-odd-bandwidth.json --pause-marker Figure38-123/PAUSE --pause-marker Figure38-124/PAUSE"

N81_ANCHOR_RATES = [-0.006666572502193158, -0.004370446812658968]
N81_ANCHOR_SIGNS = [1, -1]
N81_ANCHOR_TOL = 0.01
N63_EVIDENCE = {
    0.09: {"rates_by_identity": [-0.006761007216644299, -0.004424402291148821],
           "exchange_signs_by_identity": [1, -1],
           "field_path": "Figure38-123/positive_odd_quadrature/positive-odd-n63-gain-0.090000.npy",
           "field_sha256": "94796e9626e44e7e7875ebd26f383a29ed30458897aab ea462e4f82630308aec".replace(" ", "")},
    0.095: {"rates_by_identity": [-0.006507892558056727, -0.0042393606823145635],
            "exchange_signs_by_identity": [1, -1],
            "field_path": "Figure38-123/positive_odd_quadrature/positive-odd-n63-gain-0.095000.npy",
            "field_sha256": "35555ad9ace9798c96876e6ad23898c4739ca60d8af0a945268a6002734acb47"},
    0.10: {"rates_by_identity": [-0.006271463174257197, -0.004069973792568682],
           "exchange_signs_by_identity": [1, -1],
           "field_path": "Figure38-123/positive_odd_quadrature/positive-odd-n63-gain-0.100000.npy",
           "field_sha256": "75112be8a82c4223c053b0d632ef0584a97bc1539e1e34bd6c8de59a41bf0524"},
}


def relative_rate_difference(n81_rate, n63_rate):
    n81_rate = float(n81_rate)
    n63_rate = float(n63_rate)
    if not (math.isfinite(n81_rate) and math.isfinite(n63_rate)) or n81_rate == 0.0:
        raise ValueError("relative-rate comparison requires finite nonzero N81 rate")
    return abs(n81_rate - n63_rate) / abs(n81_rate)


def sensitivity_summary(relative_values, threshold=0.001):
    values = [float(value) for value in relative_values]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("sensitivity summary requires finite values")
    within = [value <= threshold for value in values]
    return {
        "threshold": float(threshold),
        "threshold_percent": float(threshold * 100.0),
        "result": "passed" if all(within) else "failed",
        "all_identity_matches_within_threshold": all(within),
        "minimum_observed_relative_difference": min(values),
        "maximum_observed_relative_difference": max(values),
        "within_threshold_flags": within,
    }


def require_matching_exchange_signs(reference, current):
    reference = [int(value) for value in reference]
    current = [int(value) for value in current]
    if reference != current:
        raise ArithmeticError("N63/N81 exchange signs mismatch")


def load_reference_reports(project_root):
    root = Path(project_root)
    quadrature_path = root / "reports" / "bressloff-positive-odd-quadrature.json"
    endpoint_path = root / "reports" / "bressloff-positive-odd-endpoint.json"
    if not quadrature_path.is_file() or not endpoint_path.is_file():
        raise FileNotFoundError("required generated reference report is missing")
    quadrature = json.loads(quadrature_path.read_text(encoding="utf-8"))
    endpoint = json.loads(endpoint_path.read_text(encoding="utf-8"))
    if quadrature.get("format") != "bressloff-positive-odd-quadrature-v1":
        raise ValueError("unexpected positive-odd-quadrature reference format")
    if endpoint.get("format") != "bressloff-positive-odd-endpoint-v1":
        raise ValueError("unexpected positive-odd-endpoint reference format")
    states = quadrature.get("states", [])
    if len(states) != len(TARGET_GAINS):
        raise ValueError("positive-odd-quadrature reference must contain three states")
    evidence = {}
    for expected_gain, row, expected in zip(TARGET_GAINS, states, N63_EVIDENCE.values()):
        if float(row.get("target_excess_gain")) != expected_gain:
            raise ValueError("positive-odd-quadrature gains are not the expected three records")
        rates = [float(value) for value in row.get("rates_by_identity", [])]
        signs = [1 if float(value) > 0 else -1 for value in row.get("exchange_correlation_by_identity", [])]
        if rates != expected["rates_by_identity"] or signs != expected["exchange_signs_by_identity"]:
            raise ValueError("positive-odd-quadrature reference rates or signs are stale")
        evidence[expected_gain] = dict(expected)
    endpoint_states = endpoint.get("states", [])
    if not endpoint_states or float(endpoint_states[0].get("target_excess_gain")) != 0.09:
        raise ValueError("positive-odd-endpoint reference is missing the 9% anchor")
    endpoint_anchor = endpoint_states[0]
    anchor_rates = [float(value) for value in endpoint_anchor.get("rates_by_identity", [])]
    anchor_signs = [1 if float(value) > 0 else -1
                    for value in endpoint_anchor.get("anchor_rate_guard", {}).get("current_exchange_signs", [])]
    if anchor_rates != N81_ANCHOR_RATES or anchor_signs != N81_ANCHOR_SIGNS:
        raise ValueError("positive-odd-endpoint anchor rates or signs are stale")
    return {"n63_evidence": evidence, "n81_anchor_rates": anchor_rates,
            "n81_anchor_signs": anchor_signs}


def memory_guard():
    if os.name == "nt":
        result = subprocess.run(["powershell", "-NoProfile", "-Command",
                                 "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
                                check=True, capture_output=True, text=True)
        free_gib = float(result.stdout.strip()) / 1048576.0
    else:
        raise RuntimeError("free physical memory guard is only implemented for Windows")
    if free_gib <= 3.0:
        raise RuntimeError(f"free physical memory is not above 3 GiB: {free_gib:.6f}")
    return free_gib


def check_pause(markers):
    for marker in markers:
        if marker and Path(marker).exists():
            raise RuntimeError(f"pause marker present: {marker}")


def public_relative_path(path):
    value = Path(path)
    if value.is_absolute() or "private" in {part.lower() for part in value.parts}:
        raise ValueError("generated metadata must use a public relative path")
    return value.as_posix()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def report_skeleton():
    return {
        "format": "bressloff-positive-odd-bandwidth-v1",
        "model_family": "bressloff_orientation_hypercolumn",
        "source_key": "bressloff-2001",
        "implementation_status": "bounded N81 5N corrected positive-arm bandwidth sensitivity diagnostic",
        "public_claim_level": "finite-grid sampled diagnostic; no continuum or branch claim",
        "rights_status": "generated summary metrics only",
        "calibration_claim_allowed": False,
        "stability_claim_allowed": False,
        "branch_claim_allowed": False,
        "finite_grid_only": True,
        "false_claim_flags": {
            "changed_quadrature_only": True,
            "no_continuum_claim": True,
            "no_branch_claim": True,
            "no_threshold_relaxation": True,
        },
    }


def _imports():
    repo_tools = Path.cwd() / "tools"
    if not (repo_tools / "bressloff_oversample.py").exists():
        raise RuntimeError("run from the project repository root so shared tools are available")
    sys.path.insert(0, str(repo_tools))
    import bressloff_connection as connection
    import bressloff_odd_switch as odd_switch
    import bressloff_oversample as oversample
    import bressloff_positive_odd_extension as extension
    import bressloff_sectors as sectors
    import bressloff_triad as triad
    return connection, odd_switch, oversample, extension, sectors, triad


def _even(field, b):
    return b.even(field)


def _correct_5n(field, h, gain, b, oversample, pause_markers, max_iter=12):
    """One retained-field Newton solve whose response quadrature is exactly 5N."""
    a = oversample.Padded(h, 5 * h.n, gain)
    history = []
    for iteration in range(max_iter + 1):
        check_pause(pause_markers)
        response, slope = b.response(a.lift(field), h.bias)
        residual = a.mu * a.native(response) - field
        error = float(abs(residual).max())
        history.append(error)
        if error < 2e-13:
            return field, history
        if not (np_isfinite(field) and np_isfinite(residual)):
            raise ArithmeticError("non-finite 5N Newton state")
        if iteration == max_iter:
            raise ArithmeticError("5N Newton correction limit")

        def action(vector):
            delta = _even(vector.reshape(field.shape), b)
            return a.derivative(delta, slope).ravel()

        from scipy.sparse.linalg import LinearOperator, gmres
        operator = LinearOperator((field.size, field.size), matvec=action, dtype=float)
        delta, status = gmres(operator, -residual.ravel(), rtol=2e-8, atol=2e-13,
                              restart=100, maxiter=10)
        if status:
            raise ArithmeticError(f"unresolved 5N GMRES {status}")
        candidate = _even(field + delta.reshape(field.shape), b)
        candidate_error = float(abs(oversample.Padded(h, 5 * h.n, gain).rhs(candidate)).max())
        if candidate_error >= error:
            accepted = False
            for scale in (0.5, 0.25, 0.125):
                trial = _even(field + scale * delta.reshape(field.shape), b)
                trial_error = float(abs(oversample.Padded(h, 5 * h.n, gain).rhs(trial)).max())
                if trial_error < error:
                    candidate, accepted = trial, True
                    break
            if not accepted:
                raise ArithmeticError("5N Newton line search stalled")
        field = candidate
    raise ArithmeticError("unreachable 5N correction")


def np_isfinite(value):
    import numpy as np
    return bool(np.isfinite(value).all())


def _assignment(previous, current):
    import numpy as np
    left = previous / np.linalg.norm(previous, axis=1, keepdims=True)
    right = current / np.linalg.norm(current, axis=1, keepdims=True)
    matrix = abs(left @ right.T)
    choices = [(p, [float(matrix[i, p[i]]) for i in range(2)])
               for p in itertools.permutations(range(2))]
    permutation, overlaps = max(choices, key=lambda x: sum(x[1]))
    return {"permutation": list(permutation), "overlaps": overlaps,
            "overlap_matrix": matrix.tolist(), "threshold": OVERLAP_TOL,
            "accepted": min(overlaps) >= OVERLAP_TOL}


def _assignment_from_matrix(matrix, threshold=OVERLAP_TOL):
    import numpy as np
    matrix = np.asarray(matrix, dtype=float)
    choices = [(p, [float(matrix[i, p[i]]) for i in range(2)])
               for p in itertools.permutations(range(2))]
    permutation, overlaps = max(choices, key=lambda x: sum(x[1]))
    return {"permutation": list(permutation), "overlaps": overlaps,
            "overlap_matrix": matrix.tolist(), "threshold": float(threshold),
            "accepted": bool(min(overlaps) >= threshold)}


def remap_assignment(assignment, row_permutation):
    """Permute saved previous-state rows, then recompute the assignment."""
    if assignment is None:
        return None
    import numpy as np
    matrix = np.asarray(assignment["overlap_matrix"], dtype=float)
    permuted = matrix[np.asarray(row_permutation, dtype=int), :]
    return _assignment_from_matrix(permuted, assignment.get("threshold", OVERLAP_TOL))


def verify_anchor(prior_rates, prior_exchange, rank_rates, rank_exchange, tolerance=1e-8):
    """Derive a unique rank-to-identity map from the generated 9% anchor."""
    candidates = []
    for permutation in itertools.permutations(range(2)):
        errors = []
        relative_errors = []
        valid_rates = True
        for i in range(2):
            prior = float(prior_rates[i])
            current = float(rank_rates[permutation[i]])
            if not (math.isfinite(prior) and math.isfinite(current)) or prior == 0.0:
                valid_rates = False
                break
            errors.append(abs(current - prior))
            relative_errors.append(abs(current - prior) / abs(prior))
        if not valid_rates:
            candidates.append((float("inf"), permutation, False, False, [], []))
            continue
        signs_match = all(float(prior_rates[i]) * float(rank_rates[permutation[i]]) > 0 for i in range(2))
        exchange_match = all(float(prior_exchange[i]) * float(rank_exchange[permutation[i]]) > 0 for i in range(2))
        candidates.append((max(relative_errors), permutation, signs_match, exchange_match,
                           errors, relative_errors))
    valid = [item for item in candidates if item[2] and item[3] and item[0] < tolerance]
    if len(valid) != 1:
        raise ArithmeticError("9% anchor permutation is not unique under rate/sign guards")
    relative_error, permutation, _, _, errors, relative_errors = valid[0]
    return {"permutation": list(permutation), "rate_errors": errors,
            "relative_rate_errors": relative_errors,
            "max_rate_error": float(max(errors)),
            "max_relative_rate_error": float(relative_error),
            "rate_tolerance": tolerance, "rate_tolerance_kind": "relative",
            "prior_identity_exchange_signs": [1 if x > 0 else -1 for x in prior_exchange],
            "rank_exchange_signs": [1 if x > 0 else -1 for x in rank_exchange],
            "signs_match": True, "exchange_signs_match": True}


def _odd_modes(h, field, gain, oversample, extension, sectors, triad, b, pause_markers):
    import numpy as np
    check_pause(pause_markers)
    a5 = oversample.Padded(h, 5 * h.n, gain)
    a7 = oversample.Padded(h, 7 * h.n, gain)
    basis, singular = extension.translations(field)
    _, slope7 = b.response(a7.lift(field), h.bias)
    block = triad.Odd(sectors.Field(a5, field), (0.0, 0.0))
    first, second = block.pair()
    modes = []
    for rank, (rate, eigen_error, vector) in enumerate((first, second), 1):
        delta, observed, defect = triad.probe(a5, field, rate, vector)
        _, raw_norm, original_overlap, quotient, fraction = extension.quotient_vector(delta, basis)
        derivative7 = a7.derivative(quotient.reshape(field.shape), slope7).ravel()
        projected = derivative7 - basis @ (basis.T @ derivative7)
        quotient_error = float(np.linalg.norm(projected - rate * quotient))
        if not (np.isfinite(quotient_error) and quotient_error < QUOTIENT_TOL):
            raise ArithmeticError("7N projected quotient residual failed")
        modes.append({
            "rank_by_5n_odd_sector_rate": rank,
            "rate": float(rate),
            "physical_observed_rate_5n": float(observed),
            "rate_difference_observed_minus_5n": float(abs(observed - rate)),
            "odd_sector_quotient_residual_5n": float(eigen_error),
            "physical_finite_difference_residual_5n": float(defect),
            "full_7n_projected_quotient_eigen_residual": quotient_error,
            "absolute_translation_overlaps": [float(abs(x)) for x in original_overlap],
            "translation_overlap_squared": float(np.sum((basis.T @ quotient) ** 2)),
            "raw_physical_norm": raw_norm,
            "retained_norm_fraction": float(fraction),
            "exchange_correlation": extension.exchange_correlation(quotient.reshape(field.shape)),
            "accepted_as_real_physical_mode": True,
            "_vector": quotient,
        })
    return modes, [float(x) for x in singular]


def _row(h, field, gain, oversample, extension, sectors, triad, b, pause_markers):
    import numpy as np
    controls = {}
    for multiple in RESPONSE_MULTIPLES:
        check_pause(pause_markers)
        padded = oversample.Padded(h, multiple * h.n, gain)
        controls[str(multiple)] = {
            "stationary_residual": float(abs(padded.rhs(field)).max()),
            "independent_residual": float(abs(oversample.independent_rhs(padded, field)).max()),
        }
    amps = h.waves.conj() @ field.ravel() / field.size
    real_amps = h.waves.real @ field.ravel() / field.size
    phase = float(np.angle(np.prod(amps)))
    if not (controls["5"]["stationary_residual"] < RESIDUAL_TOL and
            controls["7"]["stationary_residual"] < RESIDUAL_TOL):
        raise ArithmeticError("5N/7N residual acceptance failed")
    extension.guard_positive_even(field, real_amps, phase)
    modes, singular = _odd_modes(h, field, gain, oversample, extension, sectors, triad, b, pause_markers)
    return {"target_excess_gain": float(gain), "controls": controls,
            "invariants": {"amplitudes_real": [float(x) for x in real_amps],
                           "amplitudes_complex": [[float(x.real), float(x.imag)] for x in amps],
                           "product_phase": phase,
                           "inversion_even_relative_residual": extension.even_residual(field)},
            "translation_singular_values": singular, "translation_basis_rank": 2,
            "modes": modes}


def online_run(args):
    os.environ.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    check_pause(args.pause_marker)
    memory_guard()
    import numpy as np
    connection, odd_switch, oversample, extension, sectors, triad = _imports()
    del connection, odd_switch
    study_root = Path(args.study_root)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    source = study_root / "Figure38-123" / "positive_odd_endpoint" / "positive-odd-endpoint-n81-gain-0.090000.npy"
    if sha256(source) != SEED_SHA256:
        raise ValueError("seed SHA256 mismatch")
    field = np.load(source, allow_pickle=False)
    if field.shape != (RETAINED_N, RETAINED_N, ANGULAR_M):
        raise ValueError("unexpected seed shape")
    h = oversample.b.Hexagon("even", RETAINED_N, ANGULAR_M)
    previous_vectors = None
    states = []
    for index, gain in enumerate(TARGET_GAINS, 1):
        check_pause(args.pause_marker)
        memory_guard()
        field, history = _correct_5n(field, h, gain, oversample.b, oversample, args.pause_marker)
        row = _row(h, field, gain, oversample, extension, sectors, triad, oversample.b, args.pause_marker)
        vectors = np.asarray([mode.pop("_vector") for mode in row["modes"]])
        assignment = None if previous_vectors is None else _assignment(previous_vectors, vectors)
        if assignment is not None and not assignment["accepted"]:
            raise ArithmeticError("ambiguous odd-mode identity assignment")
        permutation = [0, 1] if assignment is None else assignment["permutation"]
        overlaps = [None, None] if assignment is None else assignment["overlaps"]
        row["newton_5n_residual_history"] = history
        row["mode_assignment"] = assignment
        row["identity_modes"] = []
        for identity, rank in enumerate(permutation, 1):
            mode = dict(row["modes"][rank])
            mode.update({"identity": identity, "overlap_with_previous_identity": overlaps[identity - 1]})
            row["identity_modes"].append(mode)
        row["input"] = {"path": f"Figure38-124/positive_odd_bandwidth/positive-odd-bandwidth-n81-gain-{gain:.6f}.npy",
                         "shape": list(field.shape)}
        path = work / f"positive-odd-bandwidth-n81-gain-{gain:.6f}.npy"
        np.save(path, field, allow_pickle=False)
        row["input"]["sha256"] = sha256(path)
        states.append(row)
        checkpoint = work / f"checkpoint-{index:02d}.json"
        checkpoint.write_text(json.dumps({"state": row, "checkpoint": index}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        previous_vectors = vectors[permutation]

def raw_states(work):
    states = []
    for index, gain in enumerate(TARGET_GAINS, 1):
        path = Path(work) / f"checkpoint-{index:02d}.json"
        data = json.loads(path.read_bytes())
        row = data["state"]
        expected = f"Figure38-124/positive_odd_bandwidth/positive-odd-bandwidth-n81-gain-{gain:.6f}.npy"
        if (data["checkpoint"] != index or row.get("target_excess_gain") != gain
                or row.get("input", {}).get("path") != expected or "rates_by_identity" in row):
            raise ValueError(f"expected original checkpoint at gain {gain}")
        states.append(row)
    return states


def make_report(states):
    report = report_skeleton()
    report.update({
        "retained_grid": RETAINED_N, "orientations": ANGULAR_M,
        "response_quadrature": {"solver": "5N", "independent_validation": "7N", "comparison": "3N"},
        "spatial_bandwidth": "N81 continuation from verified positive-odd-endpoint +9% input",
        "seed": {"path": "Figure38-123/positive_odd_endpoint/positive-odd-endpoint-n81-gain-0.090000.npy", "sha256": SEED_SHA256},
        "correction": "sequential N81 retained-field Newton correction using 5N response quadrature",
        "gains": list(TARGET_GAINS), "states": states, "real_rate_sign_change_brackets": [],
        "exchange_correlation_convention": "R u[i,j,k]=u[i,(-i-j)%N,(-k)%M]",
        "limits": ["3N is comparison only; 5N is the correction quadrature and 7N is independent validation.",
                   "Modes are finite-grid translation-quotient diagnostics; no continuum claim follows.",
                   "The N81 +9% identity anchor uses the verified endpoint rates, exchange signs, and a strict 1% rate guard.",
                   "N63 comparisons use the existing positive-odd-quadrature 5N evidence; they do not assign N81 ranks.",
                   "Identity tracking after the anchor requires one-to-one overlaps at least 0.9; no interpolation or threshold relaxation is used."],
        "reproducible_cli": {"online": CLI_ONLINE, "from_checkpoints": CLI_REPLAY},
    })
    return report


def _offline_imports():
    repo_tools = Path.cwd() / "tools"
    if not (repo_tools / "bressloff_oversample.py").exists():
        raise RuntimeError("run from the project repository root so shared tools are available")
    sys.path.insert(0, str(repo_tools))
    import bressloff_oversample as oversample
    import bressloff_positive_odd_extension as extension
    return oversample, extension


def _stored_controls(field, h, gain, oversample):
    controls = {}
    for multiple in RESPONSE_MULTIPLES:
        padded = oversample.Padded(h, multiple * h.n, gain)
        controls[str(multiple)] = {
            "stationary_residual": float(abs(padded.rhs(field)).max()),
            "independent_residual": float(abs(oversample.independent_rhs(padded, field)).max()),
        }
    return controls


def _translation_pinning(field, h, gain, oversample, extension):
    import numpy as np
    basis, singular = extension.translations(field)
    result = {"translation_basis_rank": 2,
              "translation_singular_values": [float(x) for x in singular],
              "direct_normalized_translation_derivative_l2": {}}
    for multiple in (5, 7):
        padded = oversample.Padded(h, multiple * h.n, gain)
        _, slope = oversample.b.response(padded.lift(field), h.bias)
        values = []
        for column in range(2):
            derivative = padded.derivative(basis[:, column].reshape(field.shape), slope)
            values.append(float(np.linalg.norm(derivative.ravel())))
        result["direct_normalized_translation_derivative_l2"][str(multiple)] = values
    return result


def _validate_saved_modes(state):
    if len(state.get("modes", ())) != 2:
        raise ArithmeticError("two rank-ordered modes required")
    if state.get("translation_basis_rank") != 2:
        raise ArithmeticError("saved translation rank is not two")
    for mode in state["modes"]:
        import math
        if not all(math.isfinite(mode[key]) for key in ("rate", "exchange_correlation",
                   "rate_difference_observed_minus_5n", "physical_finite_difference_residual_5n",
                   "odd_sector_quotient_residual_5n", "full_7n_projected_quotient_eigen_residual")):
            raise ArithmeticError("nonfinite mode")
        if not mode.get("accepted_as_real_physical_mode"):
            raise ArithmeticError("saved odd mode is not accepted")
        if mode["rate_difference_observed_minus_5n"] >= 1e-8:
            raise ArithmeticError("saved 5N probe rate error exceeds 1e-8")
        if mode["physical_finite_difference_residual_5n"] >= 5e-9:
            raise ArithmeticError("saved 5N probe residual exceeds original threshold")
        if mode["odd_sector_quotient_residual_5n"] >= 1e-10:
            raise ArithmeticError("saved 5N odd quotient residual exceeds original threshold")
        if mode["full_7n_projected_quotient_eigen_residual"] >= 1e-10:
            raise ArithmeticError("saved 7N projected quotient residual exceeds threshold")


def run(args):
    """Generate raw states once, then assemble in the original identity order."""
    if not args.from_checkpoints:
        online_run(args)
    os.environ.update({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    check_pause(args.pause_marker)
    memory_guard()
    import copy
    import numpy as np
    oversample, extension = _offline_imports()
    references = load_reference_reports(args.project_root)
    n63_evidence = references["n63_evidence"]
    n81_anchor_rates = references["n81_anchor_rates"]
    n81_anchor_signs = references["n81_anchor_signs"]
    report = make_report(raw_states(args.work_dir))
    if len(report["states"]) != len(TARGET_GAINS):
        raise ValueError("exactly three checkpoint states are required")
    first = report["states"][0]
    rank_rates = [mode["rate"] for mode in first["modes"]]
    rank_exchange = [mode["exchange_correlation"] for mode in first["modes"]]
    anchor = verify_anchor(n81_anchor_rates, n81_anchor_signs,
                           rank_rates, rank_exchange, tolerance=N81_ANCHOR_TOL)
    if anchor["permutation"] != [1, 0]:
        raise ArithmeticError("unexpected 9% anchor permutation")

    work = Path(args.work_dir)
    h = oversample.b.Hexagon("even", RETAINED_N, ANGULAR_M)
    old_states = copy.deepcopy(report["states"])
    states = []
    for index, state in enumerate(old_states, 1):
        check_pause(args.pause_marker)
        memory_guard()
        array_path = work / Path(state["input"]["path"]).name
        if sha256(array_path) != state["input"]["sha256"]:
            raise ValueError(f"saved array hash mismatch: {array_path.name}")
        field = np.load(array_path, allow_pickle=False)
        if field.shape != (RETAINED_N, RETAINED_N, ANGULAR_M):
            raise ValueError("unexpected saved field shape")
        gain = float(state["target_excess_gain"])
        controls = _stored_controls(field, h, gain, oversample)
        if any(not 0 <= controls[str(m)][key] < RESIDUAL_TOL for m in (5, 7) for key in ("stationary_residual", "independent_residual")):
            raise ArithmeticError("offline 5N/7N residual check failed")
        _validate_saved_modes(state)
        state["controls"] = controls
        state["translation_pinning"] = _translation_pinning(field, h, gain, oversample, extension)
        pinning = state["translation_pinning"]["direct_normalized_translation_derivative_l2"]
        if any(not 0 <= x < extension.TRANSLATION_NULL_TOL for norms in pinning.values() for x in norms):
            raise ArithmeticError("translation residual exceeds threshold")
        state["modes"] = old_states[index - 1]["modes"]
        if index == 1:
            row_permutation = anchor["permutation"]
            state["mode_assignment"] = {
                "permutation": list(row_permutation),
                "overlaps": [None, None], "overlap_matrix": None,
                "threshold": OVERLAP_TOL, "accepted": True,
                "kind": "verified endpoint-report 9% anchor"}
        else:
            row_permutation = anchor["permutation"]
            state["mode_assignment"] = remap_assignment(old_states[index - 1]["mode_assignment"], row_permutation)
        if not state["mode_assignment"]["accepted"]:
            raise ArithmeticError("ambiguous remapped identities")
        state["identity_modes"] = []
        overlaps = state["mode_assignment"]["overlaps"]
        for identity, rank in enumerate(state["mode_assignment"]["permutation"], 1):
            mode = dict(state["modes"][rank])
            mode.update({"identity": identity, "rank_at_state": rank + 1,
                         "overlap_with_previous_identity": overlaps[identity - 1]})
            state["identity_modes"].append(mode)
        state["rates_by_identity"] = [mode["rate"] for mode in state["identity_modes"]]
        state["exchange_correlation_by_identity"] = [mode["exchange_correlation"] for mode in state["identity_modes"]]
        evidence = n63_evidence[gain]
        n63_rates = evidence["rates_by_identity"]
        n81_signs = [1 if x > 0 else -1 for x in state["exchange_correlation_by_identity"]]
        require_matching_exchange_signs(evidence["exchange_signs_by_identity"], n81_signs)
        relative = [relative_rate_difference(state["rates_by_identity"][i], n63_rates[i]) for i in range(2)]
        state["n63_5n_comparison"] = {
            "evidence_path": evidence["field_path"],
            "evidence_field_sha256": evidence["field_sha256"],
            "evidence_rates_by_identity": n63_rates,
            "n81_minus_n63_rate": [state["rates_by_identity"][i] - n63_rates[i] for i in range(2)],
            "relative_rate_difference": relative,
            "relative_rate_difference_denominator": "absolute N81 rate (finer-grid denominator)",
            "n63_exchange_signs_by_identity": evidence["exchange_signs_by_identity"],
            "n81_exchange_signs_by_identity": n81_signs,
            "exchange_signs_match": [True, True],
            "within_0_1_percent": [value <= 0.001 for value in relative],
            "rank_assignment_scope": "N81 identities only; N63 values are comparison evidence",
        }
        states.append(state)

    brackets = []
    for identity in range(2):
        for left, right in zip(states, states[1:]):
            left_rate, right_rate = left["rates_by_identity"][identity], right["rates_by_identity"][identity]
            overlap = right["identity_modes"][identity]["overlap_with_previous_identity"]
            if left_rate * right_rate < 0 and overlap is not None and overlap >= OVERLAP_TOL:
                brackets.append({"identity": identity + 1, "left_gain": left["target_excess_gain"],
                                 "right_gain": right["target_excess_gain"], "left_rate": left_rate,
                                 "right_rate": right_rate, "tracked_overlap": overlap})
    report["states"] = states
    if len(states) != 3 or any(not all(mode.get("accepted_as_real_physical_mode") for mode in state["modes"])
                               for state in states):
        raise ArithmeticError("exactly three accepted gain records are required")
    report["accepted_state_count"] = len(states)
    report["all_states_accepted"] = True
    report["identity_anchor"] = {
        "source_report": "reports/bressloff-positive-odd-endpoint.json",
        "source_kind": "endpoint report",
        "source_gain": 0.09, "source_rates_by_identity": n81_anchor_rates,
        "source_exchange_signs_by_identity": n81_anchor_signs,
        "rank_rates_at_anchor": rank_rates, "rank_exchange_signs_at_anchor": [1 if x > 0 else -1 for x in rank_exchange],
        **anchor,
    }
    report["identity_rate_sequences"] = [[state["rates_by_identity"][i] for state in states] for i in range(2)]
    report["exchange_correlation_by_identity"] = [[state["exchange_correlation_by_identity"][i] for state in states] for i in range(2)]
    report["real_rate_sign_change_brackets"] = brackets
    all_relative = [value for state in states for value in state["n63_5n_comparison"]["relative_rate_difference"]]
    sensitivity = sensitivity_summary(all_relative)
    report["sensitivity_test"] = {
        "name": "N63-to-N81 spatial rate sensitivity",
        **sensitivity,
        "metric": "absolute identity-matched odd-rate relative difference",
        "denominator": "absolute N81 rate (finer-grid denominator)",
        "reference_report": "reports/bressloff-positive-odd-quadrature.json",
        "accepted_state_count": len(states),
        "scope": "three sampled gains only; no global convergence claim",
    }
    report["conclusion"] = ("A sign bracket requires further refinement." if brackets
                            else "No sign change was detected among the sampled gains.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-root", type=Path, default=Path("."))
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--from-checkpoints", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause-marker", type=Path, action="append", required=True)
    run(parser.parse_args())
