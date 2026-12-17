"""Low-storage matrix-free Newton correction for one generalized spatial mode.

Callbacks are strictly S-only and K-only.  The implementation uses H=-SJ and
never forms a matrix: J=mu*K*S-I and H=S-mu*S*K*S.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import hashlib
import json
import os
import re
import time

import numpy as np

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

Array = np.ndarray
Callback = Callable[[Array], Array | None]
CHUNK = 65536


class PauseRequested(RuntimeError):
    """A configured pause sentinel or callback requested a clean stop."""


@dataclass
class NewtonResult:
    status: str
    x: Array
    decay: float
    rate: float
    physical_residual: float
    norm_error: float
    newton_iterations: int
    cg_iterations: int
    elapsed_seconds: float
    curvature_breakdowns: int
    actions: int
    restarted: bool = False


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_array(path: Path, value: Array) -> str:
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return _file_sha256(path)


def _write_json(path: Path, value: dict) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    with path.open("xb") as stream:
        stream.write(encoded)
        stream.write(b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_reparse(path: Path) -> bool:
    try:
        attributes = path.stat(follow_symlinks=False).st_file_attributes
    except (AttributeError, OSError):
        return path.is_symlink()
    return bool(attributes & 0x400) or path.is_symlink()


_GENERATION = re.compile(r"generation-[0-9]{19}\Z")


class _CheckpointJournal:
    """Bounded atomic journal for a Newton base and restarted CG delta."""

    def __init__(self, path: Path, binding: dict, resume: bool):
        self.root = Path(path)
        self.binding = binding
        self.base_file = None
        self.owned_generations = []
        self.state = None
        if self.root.exists() and _is_reparse(self.root):
            raise ValueError("checkpoint root is a reparse point")
        if resume:
            if not self.root.is_dir():
                raise FileNotFoundError("checkpoint directory is missing")
            if _is_reparse(self.root / "latest.json"):
                raise ValueError("checkpoint pointer is a reparse point")
            if not (self.root / "latest.json").is_file():
                raise ValueError("checkpoint journal has no published state")
        else:
            if self.root.exists() and any(self.root.iterdir()):
                raise FileExistsError("checkpoint directory is occupied")
            self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _relative(path_text: str, expected_name: str) -> Path:
        path = Path(path_text)
        if (path.is_absolute() or len(path.parts) != 2 or
                not _GENERATION.fullmatch(path.parts[0]) or
                path.parts[1] != expected_name):
            raise ValueError("checkpoint path escapes journal")
        return path

    def _validate_scalar_state(self, state: dict) -> None:
        if state.get("phase") not in ("cg", "outer"):
            raise ValueError("invalid checkpoint phase")
        integer_fields = ("newton_index", "completed_newton", "cg_iter_completed",
                          "total_cg", "breakdowns")
        for field in integer_fields:
            value = state.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("invalid checkpoint counter")
        if state["newton_index"] > self.binding["max_newton"]:
            raise ValueError("checkpoint Newton budget exceeded")
        if state["cg_iter_completed"] > self.binding["max_cg"]:
            raise ValueError("checkpoint CG budget exceeded")
        if state["completed_newton"] > state["newton_index"]:
            raise ValueError("checkpoint Newton counters disagree")
        for field in ("decay", "cg_decay", "initial_rr"):
            value = state.get(field)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not np.isfinite(value):
                raise ValueError("non-finite checkpoint scalar")
        if state["initial_rr"] <= 0.0:
            raise ValueError("invalid checkpoint initial residual")
        owned = state.get("owned_generations")
        if (not isinstance(owned, list) or not owned or len(owned) > 2 or
                any(not isinstance(item, str) or not _GENERATION.fullmatch(item) for item in owned)):
            raise ValueError("invalid owned generation list")

    def _read_generation_state(self, generation: str) -> dict:
        if not _GENERATION.fullmatch(generation):
            raise ValueError("malformed generation name")
        directory = self.root / generation
        state_path = directory / "state.json"
        if _is_reparse(directory) or _is_reparse(state_path):
            raise ValueError("checkpoint generation is a reparse point")
        try:
            record = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError("corrupt checkpoint generation") from exc
        if (not isinstance(record, dict) or record.get("binding") != self.binding or
                record.get("state_hash") != _canonical_hash(record.get("state"))):
            raise ValueError("checkpoint generation integrity mismatch")
        state = record.get("state")
        if not isinstance(state, dict) or state.get("binding") != self.binding:
            raise ValueError("invalid checkpoint generation state")
        return state

    def _retire_generation(self, generation: str) -> None:
        """Remove only a fully validated, explicitly journal-owned generation."""
        state = self._read_generation_state(generation)
        directory = self.root / generation
        allowed = {"state.json"}
        for field, filename in (("base_file", "base-x.npy"), ("delta_file", "delta.npy")):
            relative = state.get(field)
            if relative is not None:
                expected = self._relative(relative, filename)
                # A delta generation intentionally points at the earlier base
                # generation. Validate that metadata, but never touch that
                # external base while retiring this delta-only directory.
                if field == "delta_file" and expected.parts[0] != generation:
                    raise ValueError("generation file ownership mismatch")
                if field == "base_file" and expected.parts[0] != generation:
                    if expected.parts[0] not in state["owned_generations"]:
                        raise ValueError("checkpoint base generation is not owned")
                    if not isinstance(state.get("base_sha256"), str):
                        raise ValueError("checkpoint base hash metadata is invalid")
                    continue
                file_path = directory / filename
                if _is_reparse(file_path) or not file_path.is_file():
                    raise ValueError("generation file is not regular")
                expected_hash = state.get(field.replace("file", "sha256"))
                if expected_hash != _file_sha256(file_path):
                    raise ValueError("generation file hash mismatch")
                allowed.add(filename)
        entries = [item.name for item in directory.iterdir()]
        if set(entries) != allowed:
            raise ValueError("generation contains unknown files")
        for filename in ("base-x.npy", "delta.npy", "state.json"):
            if filename in allowed:
                (directory / filename).unlink()
        directory.rmdir()

    def load(self, x: Array, delta: Array) -> dict:
        try:
            latest = json.loads((self.root / "latest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError("corrupt checkpoint journal") from exc
        if (not isinstance(latest, dict) or latest.get("binding") != self.binding or
                latest.get("state_hash") != _canonical_hash(latest.get("state"))):
            raise ValueError("checkpoint binding mismatch")
        state = latest.get("state")
        if not isinstance(state, dict) or state.get("binding") != self.binding:
            raise ValueError("invalid checkpoint state")
        self._validate_scalar_state(state)
        latest_generation = state["owned_generations"][0]
        if (Path(state["base_file"]).parts[0] not in state["owned_generations"] or
                (state.get("delta_file") is not None and
                 Path(state["delta_file"]).parts[0] != latest_generation) or
                self._read_generation_state(latest_generation) != state):
            raise ValueError("checkpoint generation does not match latest state")
        base_rel = self._relative(state["base_file"], "base-x.npy")
        base_path = self.root / base_rel
        if _is_reparse(base_path.parent) or _is_reparse(base_path) or not base_path.is_file() or state.get("base_sha256") != _file_sha256(base_path):
            raise ValueError("checkpoint base hash mismatch")
        base = np.load(base_path, mmap_mode="r", allow_pickle=False)
        if base.shape != x.shape or base.dtype != np.float64 or not base.flags.c_contiguous or not _finite(base):
            raise ValueError("checkpoint base shape or dtype mismatch")
        np.copyto(x, base)
        del base
        delta.fill(0.0)
        if state.get("delta_file") is not None:
            delta_rel = self._relative(state["delta_file"], "delta.npy")
            delta_path = self.root / delta_rel
            if _is_reparse(delta_path) or not delta_path.is_file() or state.get("delta_sha256") != _file_sha256(delta_path):
                raise ValueError("checkpoint delta hash mismatch")
            saved = np.load(delta_path, mmap_mode="r", allow_pickle=False)
            if saved.shape != delta.shape or saved.dtype != np.float64 or not saved.flags.c_contiguous or not _finite(saved):
                raise ValueError("checkpoint delta shape or dtype mismatch")
            np.copyto(delta, saved)
        self.base_file = state["base_file"]
        self.owned_generations = list(state["owned_generations"])
        self.state = state
        return state

    def publish(self, state: dict, x: Array, delta: Array, *, base_new: bool) -> None:
        generation = f"generation-{time.time_ns()}"
        temporary = self.root / f"{generation}.tmp"
        final = self.root / generation
        pointer = self.root / f"{generation}.pointer.tmp"
        if temporary.exists() or final.exists() or pointer.exists():
            raise FileExistsError("checkpoint temporary name is occupied")
        temporary.mkdir()
        state = dict(state)
        state["binding"] = self.binding
        if base_new:
            base_path = temporary / "base-x.npy"
            state["base_file"] = f"{generation}/base-x.npy"
            state["base_sha256"] = _write_array(base_path, x)
        else:
            if "base_file" not in state:
                state["base_file"] = self.base_file
            if state["base_file"] is None:
                raise ValueError("CG checkpoint has no Newton base")
            state["base_sha256"] = self.state["base_sha256"]
        if state.get("phase") == "cg":
            delta_path = temporary / "delta.npy"
            state["delta_file"] = f"{generation}/delta.npy"
            state["delta_sha256"] = _write_array(delta_path, delta)
        else:
            state["delta_file"] = None
            state["delta_sha256"] = None
        base_generation = Path(state["base_file"]).parts[0]
        state["owned_generations"] = list(dict.fromkeys([generation, base_generation]))
        self._validate_scalar_state(state)
        state_hash = _canonical_hash(state)
        record = {"binding": self.binding, "state": state, "state_hash": state_hash}
        _write_json(temporary / "state.json", record)
        temporary.replace(final)
        _write_json(pointer, record)
        pointer.replace(self.root / "latest.json")
        old_owned = list(self.owned_generations)
        keep = set(state["owned_generations"])
        for old_generation in old_owned:
            if old_generation not in keep:
                self._retire_generation(old_generation)
        self.base_file = state["base_file"]
        self.owned_generations = state["owned_generations"]
        self.state = state


def _finite(value: Array) -> bool:
    for start in range(0, value.size, CHUNK):
        if not np.isfinite(value[start:min(start + CHUNK, value.size)]).all():
            return False
    return True


def _axpy(out: Array, alpha: float, value: Array) -> None:
    """In-place y += alpha*x without a full-size scalar-vector temporary."""
    for start in range(0, out.size, CHUNK):
        stop = min(start + CHUNK, out.size)
        out[start:stop] += alpha * value[start:stop]


def _scale(out: Array, alpha: float) -> None:
    for start in range(0, out.size, CHUNK):
        out[start:min(start + CHUNK, out.size)] *= alpha


class SpatialNewtonOperator:
    """Reusable operator contract with pause checks around every callback."""

    def __init__(self, multiply_S: Callback, apply_K: Callback, mu: float,
                 *, local=None, diagonal=None, pause_paths: Iterable[str | Path] = (),
                 pause_check: Callable[[], bool] | None = None,
                 require_inplace: bool = False):
        self.multiply_S = multiply_S
        self.apply_K = apply_K
        self.mu = float(mu)
        self.local = local
        self.diagonal = diagonal
        self.pause_paths = tuple(Path(p) for p in pause_paths)
        self.pause_check = pause_check
        self.require_inplace = require_inplace
        self.actions = 0

    def check_pause(self) -> None:
        self.actions += 1
        if self.pause_check is not None and self.pause_check():
            raise PauseRequested("pause callback requested stop")
        for marker in self.pause_paths:
            if marker.exists():
                raise PauseRequested(f"pause marker exists: {marker}")

    def _call(self, callback: Callback, value: Array, out: Array) -> None:
        try:
            result = callback(value, out=out)
        except TypeError:
            result = callback(value)
        if self.require_inplace and result is not None and result is not out:
            raise ValueError("lean callbacks must fill and return the supplied out buffer")
        if result is not None and result is not out:
            result = np.asarray(result)
            if result.shape != out.shape or result.dtype != np.float64 or not result.flags.c_contiguous:
                raise ValueError("callback return must be contiguous float64 with matching shape")
            np.copyto(out, result)
        if out.dtype != np.float64 or not out.flags.c_contiguous:
            raise ValueError("callback output must be contiguous float64")
        if not _finite(out):
            raise FloatingPointError("callback produced non-finite values")

    def s(self, value: Array, out: Array) -> None:
        self.check_pause(); self._call(self.multiply_S, value, out)

    def k(self, value: Array, out: Array) -> None:
        self.check_pause(); self._call(self.apply_K, value, out)

    def physical_residual(self, x: Array, sx: Array, work2: Array, out: Array,
                          decay: float) -> float:
        self.k(sx, work2)
        np.copyto(out, work2)
        _scale(out, self.mu)
        _axpy(out, decay - 1.0, x)
        value = float(np.linalg.norm(out) / max(np.linalg.norm(x), 1.0))
        if not np.isfinite(value):
            raise FloatingPointError("non-finite physical residual")
        return value


def _project(value: Array, out: Array, q0: Array, q1: Array | None) -> None:
    """Project onto the Euclidean complement of the already-MGS normals."""
    np.copyto(out, value)
    _axpy(out, -float(np.dot(q0, out)), q0)
    if q1 is not None:
        _axpy(out, -float(np.dot(q1, out)), q1)


def solve(warm: Array, multiply_S: Callback, apply_K: Callback, mu: float, *,
          verified_first: Array | None = None, tol: float = 4e-12,
          max_newton: int = 20, max_cg: int = 250, cg_tol: float = 1e-11,
          pause_paths: Iterable[str | Path] = (),
          pause_check: Callable[[], bool] | None = None,
          local=None, diagonal=None, take_ownership: bool = False,
          lean: bool = False, initial_decay_cap: float | None = None,
          checkpoint_dir: Path | None = None, checkpoint_identity: dict | None = None,
          checkpoint_every: int = 32, resume: bool = False) -> NewtonResult:
    """Correct one mode with projected matrix-free Newton and restarted CG.

    ``multiply_S`` applies S only and ``apply_K`` applies K only.  The optional
    journal is supported only by lean mode and is enabled by ``checkpoint_dir``.
    It stores two bounded generations: the latest Newton base and, while CG is
    active, its accumulated correction.  ``resume=True`` replays the projected
    right-hand side and exact shifted operator before continuing.  Journal
    files bind every numerical argument, array identity, and shape/dtype.
    """
    start = time.monotonic()
    if initial_decay_cap is not None and (not np.isfinite(initial_decay_cap) or initial_decay_cap < 0.0):
        raise ValueError("initial_decay_cap must be finite and nonnegative")
    if checkpoint_dir is not None and not lean:
        raise ValueError("checkpointing requires lean=True")
    if resume and checkpoint_dir is None:
        raise ValueError("resume requires checkpoint_dir")
    if isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, int) or checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be a positive integer")
    if checkpoint_identity is not None:
        if not isinstance(checkpoint_identity, dict):
            raise ValueError("checkpoint_identity must be a dictionary")
        try:
            json.dumps(checkpoint_identity, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("checkpoint_identity must contain portable JSON values") from exc
    if not isinstance(warm, np.ndarray) or warm.ndim != 1:
        raise ValueError("warm must be a one-dimensional numpy array")
    if warm.dtype != np.float64 or not warm.flags.c_contiguous:
        if take_ownership:
            raise ValueError("take_ownership requires contiguous float64 warm")
        x = np.ascontiguousarray(warm, dtype=np.float64).copy()
    elif take_ownership:
        x = warm
    else:
        x = warm.copy()
    if not _finite(x) or not np.any(x):
        raise ValueError("warm must be a nonzero finite float64 vector")
    if lean and not take_ownership:
        raise ValueError("lean=True requires take_ownership=True")
    n = x.size
    sx = np.empty(n, dtype=np.float64)
    work1 = np.empty(n, dtype=np.float64)
    work2 = work1 if lean else np.empty(n, dtype=np.float64)
    h = np.empty(n, dtype=np.float64)
    p = np.empty(n, dtype=np.float64)
    ap = work1 if lean else np.empty(n, dtype=np.float64)
    delta = np.empty(n, dtype=np.float64)
    sfirst = np.empty(n, dtype=np.float64) if verified_first is not None else None
    op = SpatialNewtonOperator(multiply_S, apply_K, mu, local=local, diagonal=diagonal,
                               pause_paths=pause_paths, pause_check=pause_check,
                               require_inplace=lean)
    identity = {} if checkpoint_identity is None else checkpoint_identity
    binding = {"schema": "bressloff-spatial-newton-checkpoint-v1",
               "solver_version": "spatial-newton-restarted-cg-v1", "shape": [n],
               "dtype": "float64", "mu": float(mu), "tol": float(tol),
               "cg_tol": float(cg_tol), "max_newton": int(max_newton),
               "max_cg": int(max_cg), "checkpoint_every": checkpoint_every,
               "lean": bool(lean), "initial_decay_cap": initial_decay_cap,
               "has_verified_first": verified_first is not None,
               "identity": identity}
    journal = (_CheckpointJournal(checkpoint_dir, binding, resume)
               if checkpoint_dir is not None else None)
    resume_state = journal.load(x, delta) if journal is not None and resume else None

    op.s(x, sx)
    warm_s_norm = float(np.sqrt(np.dot(x, sx)))
    if not np.isfinite(warm_s_norm) or warm_s_norm <= 0.0:
        raise ValueError("S is not positive on warm")
    first = None
    first_q1_dot = 0.0
    if verified_first is not None:
        if not isinstance(verified_first, np.ndarray) or verified_first.shape != x.shape:
            raise ValueError("verified_first shape mismatch")
        if verified_first.dtype != np.float64 or not verified_first.flags.c_contiguous:
            raise ValueError("verified_first must be contiguous float64")
        if not _finite(verified_first) or not np.any(verified_first):
            raise ValueError("verified_first must be finite and nonzero")
        first = verified_first
        op.s(first, sfirst)
        first_s_dot_first = float(np.dot(first, sfirst))
        sfirst_norm = float(np.linalg.norm(sfirst))
        if not np.isfinite(first_s_dot_first) or first_s_dot_first <= 0.0 or sfirst_norm == 0.0:
            raise ValueError("S is not positive on verified_first")
        _scale(sfirst, 1.0 / sfirst_norm)
        first_q1_dot = float(np.dot(first, sfirst))
        if abs(first_q1_dot) <= 64.0 * np.finfo(float).eps * np.linalg.norm(first):
            raise ValueError("degenerate verified_first normalization")
        warm_overlap = abs(float(np.dot(x, sfirst))) / (np.linalg.norm(x) * np.linalg.norm(sfirst))
        if warm_overlap > 1.0 - 1e-10:
            raise ValueError("warm and verified_first are essentially identical")

    completed = int(resume_state.get("completed_newton", 0)) if resume_state else 0
    total_cg = int(resume_state.get("total_cg", 0)) if resume_state else 0
    breakdowns = int(resume_state.get("breakdowns", 0)) if resume_state else 0
    resume_newton = int(resume_state.get("newton_index", 0)) if resume_state else 0
    resume_cg = bool(resume_state and resume_state.get("phase") == "cg")
    status = "max_newton"
    decay = float("nan")
    for newton in range(resume_newton, max_newton + 1):
        op.check_pause()
        continuing = resume_cg and newton == resume_newton
        if not continuing:
            if first is not None:
                _axpy(x, -float(np.dot(x, sfirst) / first_q1_dot), first)
            norm = float(np.linalg.norm(x))
            if not np.isfinite(norm) or norm == 0.0:
                raise ArithmeticError("deflation removed the warm mode")
            _scale(x, 1.0 / norm)

        op.s(x, sx)
        op.k(sx, work1)
        op.s(work1, ap)
        np.copyto(h, sx)
        _axpy(h, -op.mu, ap)
        denom = float(np.dot(x, sx))
        if not np.isfinite(denom) or denom <= 0.0:
            raise ArithmeticError("S lost positive curvature")
        decay = float(np.dot(x, h) / denom)
        physical = op.physical_residual(x, sx, work2, ap, decay)
        norm_error = abs(float(np.linalg.norm(x)) - 1.0)
        if physical < tol and norm_error < tol:
            return NewtonResult("converged", x, decay, -decay, physical, norm_error,
                                completed, total_cg, time.monotonic() - start,
                                breakdowns, op.actions, bool(resume_state))
        if newton == max_newton:
            break

        _axpy(h, -decay, sx)
        if first is not None:
            _axpy(sx, -float(np.dot(sfirst, sx)), sfirst)
        q0_norm = float(np.linalg.norm(sx))
        if q0_norm <= 64.0 * np.finfo(float).eps:
            raise ArithmeticError("degenerate projected Newton block")
        _scale(sx, 1.0 / q0_norm)
        q0 = sx
        _project(h, h, q0, sfirst)
        _scale(h, -1.0)
        cg_decay = decay
        if newton == 0 and initial_decay_cap is not None:
            cg_decay = min(decay, initial_decay_cap)
        start_cg = 0
        if continuing:
            saved_decay = float(resume_state["decay"])
            if not np.isfinite(saved_decay) or abs(saved_decay - decay) > 1e-9 * max(1.0, abs(decay)):
                raise ValueError("checkpoint Rayleigh state drifted")
            cg_decay = float(resume_state["cg_decay"])
            initial_rr = float(resume_state["initial_rr"])
            start_cg = int(resume_state["cg_iter_completed"])
            if not np.isfinite(initial_rr) or initial_rr <= 0.0 or not np.isfinite(cg_decay):
                raise ValueError("invalid checkpoint scalar state")
            expected_cg_decay = decay
            if newton == 0 and initial_decay_cap is not None:
                expected_cg_decay = min(decay, initial_decay_cap)
            if abs(cg_decay - expected_cg_decay) > 1e-12 * max(1.0, abs(expected_cg_decay)):
                raise ValueError("checkpoint CG shift does not match recomputed cap")
            # Rebuild h from the saved accumulated correction. p starts from
            # that corrected RHS, not from the uncorrected RHS.
            op.s(delta, work1)
            op.k(work1, work2)
            _scale(work2, -op.mu)
            _axpy(work2, 1.0 - cg_decay, delta)
            op.s(work2, ap)
            _project(ap, ap, q0, sfirst)
            _axpy(h, -1.0, ap)
            _project(h, h, q0, sfirst)
            np.copyto(p, h)
            rr = float(np.dot(h, h))
        else:
            np.copyto(p, h)
            rr = float(np.dot(h, h))
            initial_rr = max(rr, np.finfo(float).tiny)
            delta.fill(0.0)
            if journal is not None:
                journal.publish({"phase": "cg", "newton_index": newton,
                                 "completed_newton": completed, "cg_iter_completed": 0,
                                 "total_cg": total_cg, "breakdowns": breakdowns,
                                 "decay": decay, "cg_decay": cg_decay,
                                 "initial_rr": initial_rr}, x, delta, base_new=True)
        inner_done = rr <= (cg_tol * cg_tol) * initial_rr
        breakdowns_before = breakdowns
        last_cg = start_cg
        for cg_iter in range(start_cg, max_cg):
            if inner_done:
                break
            op.check_pause()
            op.s(p, work1)
            op.k(work1, work2)
            _scale(work2, -op.mu)
            _axpy(work2, 1.0 - cg_decay, p)
            op.s(work2, ap)
            _project(ap, ap, q0, sfirst)
            curvature = float(np.dot(p, ap))
            if not np.isfinite(curvature) or curvature <= 0.0:
                breakdowns += 1
                break
            alpha = rr / curvature
            _axpy(delta, alpha, p)
            _axpy(h, -alpha, ap)
            new_rr = float(np.dot(h, h))
            total_cg += 1
            last_cg = cg_iter + 1
            if journal is not None and (last_cg % checkpoint_every == 0 or new_rr <= (cg_tol * cg_tol) * initial_rr):
                journal.publish({"phase": "cg", "newton_index": newton,
                                 "completed_newton": completed, "cg_iter_completed": last_cg,
                                 "total_cg": total_cg, "breakdowns": breakdowns,
                                 "decay": decay, "cg_decay": cg_decay,
                                 "initial_rr": initial_rr}, x, delta, base_new=False)
            if new_rr <= (cg_tol * cg_tol) * initial_rr:
                inner_done = True
                break
            beta = new_rr / rr
            _scale(p, beta)
            _axpy(p, 1.0, h)
            rr = new_rr
        if not inner_done and rr > (cg_tol * cg_tol) * initial_rr:
            status = ("cg_breakdown" if breakdowns > breakdowns_before else "cg_iteration_cap")
            break
        _project(delta, delta, q0, sfirst)
        _axpy(x, 1.0, delta)
        completed += 1
        if journal is not None:
            journal.publish({"phase": "outer", "newton_index": newton + 1,
                             "completed_newton": completed, "cg_iter_completed": 0,
                             "total_cg": total_cg, "breakdowns": breakdowns,
                             "decay": decay, "cg_decay": cg_decay,
                             "initial_rr": initial_rr}, x, delta, base_new=True)
        resume_cg = False

    op.s(x, sx)
    physical = op.physical_residual(x, sx, work2, ap, decay)
    return NewtonResult(status, x, decay, -decay, physical,
                        abs(float(np.linalg.norm(x)) - 1.0), completed,
                        total_cg, time.monotonic() - start, breakdowns, op.actions,
                        bool(resume_state))
