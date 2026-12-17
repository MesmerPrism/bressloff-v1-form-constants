"""Scalar fixed-point radius diagnostics for the Figure 38 midpoint segment.

This is deliberately a small, JSON-native diagnostic.  It consumes already
reduced scalar bounds and angular-symbol column data; it does not load or
construct production fields, Fourier arrays, or dense operators.
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any, Iterable, Mapping


FORMAT = "bressloff-midpoint-radius-v1"


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def _positive(value: Any, name: str) -> float:
    value = _number(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _reject(reason: str, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"format": FORMAT, "status": "invalid_input", "reason": reason}
    result.update(extra)
    return result


def _symbol_rows(value: Any, m: int) -> Iterable[Iterable[Any]]:
    """Flatten M-vectors, including the generated [n,n//2+1,m] layout."""
    if isinstance(value, (list, tuple)) and len(value) == m:
        if all(not isinstance(item, (list, tuple)) for item in value):
            yield value
            return
    if not isinstance(value, (list, tuple)):
        raise ValueError("h.diag must be a nested symbol array")
    for child in value:
        yield from _symbol_rows(child, m)


def max_angular_column(local: Iterable[Iterable[Any]], diagonal: Any) -> float:
    """Return max ||h.local[:,j] + diag(h.diag[k,:]) e_j||_2 over symbols.

    ``diagonal`` is an iterable of length-M rows, one row per angular symbol,
    or the generated ``[n,n//2+1,m]`` layout.
    Only M-vectors and M-by-M local data are retained while scanning.
    """
    local_rows = [[_number(x, "h.local entry") for x in row] for row in local]
    m = len(local_rows)
    if m == 0 or any(len(row) != m for row in local_rows):
        raise ValueError("h.local must be a nonempty square matrix")
    best = 0.0
    count = 0
    for row in _symbol_rows(diagonal, m):
        values = [_number(x, "h.diag entry") for x in row]
        if len(values) != m:
            raise ValueError("each h.diag symbol must have M entries")
        for column in range(m):
            squared = 0.0
            for other in range(m):
                entry = local_rows[other][column] + (values[column] if other == column else 0.0)
                squared += entry * entry
            best = max(best, math.sqrt(squared))
        count += 1
    if count == 0:
        raise ValueError("h.diag must contain at least one angular symbol")
    return best


def calculate_constants(*, mu_max: Any, n: Any, m: Any, maxcol: Any, bias: Any) -> dict[str, float]:
    """Calculate D2 and the requested Lipschitz bound C."""
    mu_max = _positive(mu_max, "mu_max")
    n_value = _positive(n, "N")
    m_value = _positive(m, "M")
    maxcol = _positive(maxcol, "maxcol")
    bias = _number(bias, "bias")
    if abs(bias) >= 1:
        raise ValueError("|bias| must be less than 1")
    d2 = 4.0 / (3.0 * math.sqrt(3.0) * (1.0 - bias * bias))
    c = mu_max * n_value * math.sqrt(m_value) * maxcol * d2
    return {"D2": d2, "C": c, "mu_max": mu_max, "N": n_value, "M": m_value,
            "maxcol": maxcol, "bias": bias}


def evaluate_clearance(*, s: Any, tau: Any, eta: Any, constants: Mapping[str, Any]) -> dict[str, Any]:
    """Check q=s*tau against sqrt(2*C*eta) and the contraction inequalities."""
    try:
        s_value = _positive(s, "s")
        tau_value = _positive(tau, "tau")
        eta_value = _number(eta, "eta")
        if eta_value < 0:
            raise ValueError("eta must be nonnegative")
        c = _positive(constants["C"], "C")
        q = s_value * tau_value
        threshold = math.sqrt(2.0 * c * eta_value)
        radius = 2.0 * eta_value / q
        contraction = c * radius < q
        residual_bound = eta_value + 0.5 * c * radius * radius
        residual_clear = residual_bound < q * radius
        margin = q - c * radius
        passed = q > threshold and radius > 0 and contraction and residual_clear
        return {"status": "pass" if passed else "threshold_failure", "s": s_value,
                "tau": tau_value, "eta": eta_value, "q": q,
                "threshold": threshold, "clearance": q - threshold,
                "radius": radius, "contraction_margin": margin,
                "residual_bound": residual_bound, "residual_clearance": q * radius - residual_bound,
                "conditions": {"s_tau_gt_threshold": q > threshold, "radius_positive": radius > 0,
                               "C_radius_lt_s_tau": contraction, "residual_lt_s_tau_radius": residual_clear}}
    except (KeyError, TypeError, ValueError) as exc:
        return _reject(str(exc))


def evaluate_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Calculate one JSON row from either maxcol or explicit h symbols."""
    try:
        constants_input = dict(row["constants"]) if "constants" in row else dict(row)
        if "maxcol" not in constants_input:
            h = constants_input.get("h")
            if not isinstance(h, Mapping):
                raise ValueError("provide maxcol or h.local and h.diag")
            constants_input["maxcol"] = max_angular_column(h["local"], h["diag"])
        constants = calculate_constants(mu_max=constants_input["mu_max"], n=constants_input["N"],
                                        m=constants_input["M"], maxcol=constants_input["maxcol"],
                                        bias=constants_input["bias"])
        s_value = row["smin"] if "smin" in row else row["s"]
        result = evaluate_clearance(s=s_value, tau=row["tau"], eta=row["eta"], constants=constants)
        if "schur_margin" in row:
            margin = _positive(row["schur_margin"], "schur_margin")
            result["schur_margin"] = margin
        result["constants"] = constants
        return result
    except (KeyError, TypeError, ValueError) as exc:
        return _reject(str(exc))


def evaluate_interval(rows: Iterable[Mapping[str, Any]], *, left: float = -2.0, right: float = 2.0) -> dict[str, Any]:
    """Require checked, strictly touching closed rows to cover [left,right]."""
    try:
        left, right = _number(left, "left"), _number(right, "right")
        if not left < right:
            raise ValueError("interval endpoints must be increasing")
        raw_rows = list(rows)
        if not raw_rows:
            return {"format": FORMAT, "status": "missing_interval", "reason": "no interval rows"}
        validated = []
        for row in raw_rows:
            lo, hi = _number(row["lo"], "lo"), _number(row["hi"], "hi")
            if not lo < hi:
                return _reject("interval row is not finite and increasing", row=row)
            if "smin" not in row or "tau" not in row or "schur_margin" not in row:
                return _reject("interval rows require smin, tau, and schur_margin", row=row)
            try:
                _positive(row["smin"], "smin")
                _positive(row["tau"], "tau")
                _positive(row["schur_margin"], "schur_margin")
            except ValueError as exc:
                return _reject(str(exc), row=row)
            validated.append((lo, hi, row))
        ordered = sorted(validated, key=lambda item: item[0])
        cursor = left
        checked = []
        active = []
        for lo, hi, row in ordered:
            if cursor >= right:
                break
            if lo > cursor:
                return {"format": FORMAT, "status": "missing_interval", "reason": "interval gap",
                        "gap": [cursor, lo], "rows": checked}
            if hi <= cursor:
                continue
            result = evaluate_row(row)
            checked.append({"lo": lo, "hi": hi, "diagnostic": result})
            if result["status"] != "pass":
                return {"format": FORMAT, "status": "failed_diagnostic", "reason": "row failed",
                        "rows": checked}
            active.append((lo, hi, row, result))
            cursor = max(cursor, hi)
        if cursor < right:
            return {"format": FORMAT, "status": "missing_interval", "reason": "interval does not reach right endpoint",
                    "gap": [cursor, right], "rows": checked}
        eta_max = max(_number(row["eta"], "eta") for _, _, row, _ in active)
        c_max = max(result["constants"]["C"] for _, _, _, result in active)
        q_min = min(result["q"] for _, _, _, result in active)
        global_result = evaluate_clearance(s=q_min, tau=1.0, eta=eta_max, constants={"C": c_max})
        status = "pass" if global_result["status"] == "pass" else "global_threshold_failure"
        return {"format": FORMAT, "status": status, "interval": [left, right], "rows": checked,
                "global": {"eta_max": eta_max, "C_max": c_max, "min_s_tau": q_min,
                           "diagnostic": global_result}}
    except (KeyError, TypeError, ValueError) as exc:
        return _reject(str(exc))


def main() -> int:
    payload = json.load(sys.stdin)
    result = evaluate_interval(payload["rows"]) if "rows" in payload else evaluate_row(payload)
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if result["status"] in {"pass", "threshold_failure", "missing_interval", "failed_diagnostic"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
