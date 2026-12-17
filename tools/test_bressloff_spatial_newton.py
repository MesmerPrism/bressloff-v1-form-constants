"""Portable tests for the matrix-free spatial Newton core."""
import unittest
import tempfile
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

import bressloff_spatial_newton as core
from bressloff_spatial_newton import PauseRequested, solve


def dense_case(n=17):
    rng = np.random.default_rng(124)
    s = np.diag(np.linspace(1.0, 1.25, n))
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    spectrum = np.array([3.0, 3.01] + list(np.linspace(2.5, -1.0, n-2)))
    k = q @ np.diag(spectrum) @ q.T
    # S and K do not commute, while S remains real SPD.
    vals, vecs = eigh(s - .37*s@k@s, s)
    # A spatially interpolated N459 warm mode should be close to its endpoint.
    x0 = vecs[:, 0] + 1e-6*vecs[:, 1]
    x1 = vecs[:, 1] + 1e-10*vecs[:, 0]
    def ms(v, out=None):
        y = s @ v
        if out is None: return y
        out[:] = y; return out
    def ak(v, out=None):
        y = k @ v
        if out is None: return y
        out[:] = y; return out
    return s, k, vals, vecs, x0, x1, ms, ak


def lean_case(n=17):
    grid = np.arange(n, dtype=np.float64)
    sdiag = 1.0 + 0.02 * grid
    kdiag = np.array([3.0, 3.0001] + list(np.linspace(2.5, -1.0, n - 2)))
    u = 0.03 * np.sin(0.7 * grid) + 0.01
    s = np.diag(sdiag)
    k = np.diag(kdiag) + 0.01 * np.outer(u, u)
    vals, vecs = eigh(s - .37*s@k@s, s)
    aliases = []

    def apply_s(value, out=None):
        if out is None:
            return sdiag * value
        aliases.append(out is value)
        for i in range(n):
            out[i] = sdiag[i] * value[i]
        return out

    def apply_k(value, out=None):
        if out is None:
            return k @ value
        aliases.append(out is value)
        rank_one = 0.0
        for i in range(n):
            rank_one += u[i] * value[i]
        for i in range(n):
            out[i] = kdiag[i] * value[i] + 0.01 * u[i] * rank_one
        return out

    return s, k, vals, vecs, apply_s, apply_k, aliases


class SpatialNewtonTests(unittest.TestCase):

  def setUp(self):
    self.journals = {}

  def journal_path(self, name):
    scratch = tempfile.TemporaryDirectory(prefix="spatial-newton-" + name + "-")
    path = Path(scratch.name) / "journal"
    self.journals[path] = scratch
    self.addCleanup(scratch.cleanup)
    return path

  def clean_owned_tree(self, path):
    self.journals.pop(path).cleanup()

  def test_dense_adjacent_modes(self):
    s, k, vals, vecs, x0, x1, ms, ak = dense_case()
    warm_saved = x0.copy()
    got = solve(x0, ms, ak, .37, tol=4e-12, max_newton=15, max_cg=100)
    self.assertEqual(got.status, "converged", got)
    self.assertTrue(np.array_equal(x0, warm_saved))
    self.assertLess(got.physical_residual, 4e-12)
    self.assertLess(abs(got.decay - vals[0]), 2e-10)
    first_saved = vecs[:, 0].copy()
    neighbor_warm_saved = x1.copy()
    second = solve(x1, ms, ak, .37, verified_first=vecs[:, 0], tol=1e-11, max_newton=15)
    self.assertEqual(second.status, "converged", second)
    self.assertTrue(np.array_equal(x1, neighbor_warm_saved))
    self.assertTrue(np.array_equal(vecs[:, 0], first_saved))
    self.assertLess(second.physical_residual, 1e-11)
    self.assertLess(abs(second.decay - vals[1]), 2e-9)
    self.assertLess(abs(np.dot(second.x, s @ first_saved)), 2e-9)
    original_residual = .37*k@(s@second.x) + (second.decay - 1.0)*second.x
    self.assertLess(np.linalg.norm(original_residual), 1e-11)
    sfirst = s @ first_saved
    self.assertGreater(np.linalg.norm(sfirst - np.dot(first_saved, sfirst) * first_saved), 1e-3)
    q1 = sfirst / np.linalg.norm(sfirst)
    q0 = s @ x1
    q0 -= np.dot(q1, q0) * q1
    q0 /= np.linalg.norm(q0)
    self.assertLess(abs(np.dot(q0, q1)), 1e-14)
    self.assertGreater(got.cg_iterations, 0)
    self.assertLess(got.norm_error, 4e-12)


  def test_negative_curvature_and_false_convergence(self):
    n = 5
    def ms(v, out=None):
        y = 2.0*v
        if out is None: return y
        out[:] = y; return out
    def ak(v, out=None):
        y = np.diag([20., -20., 1., 2., 3.]) @ v
        if out is None: return y
        out[:] = y; return out
    for lean in (False, True):
        result = solve(np.ones(n), ms, ak, 1.0, max_newton=1, max_cg=5,
                       take_ownership=lean, lean=lean)
        self.assertIn(result.status, ("cg_breakdown", "max_newton"))
        # A projected residual can be zero while the physical residual is not.
        self.assertGreater(result.physical_residual, 1e-8)


  def test_lean_paired_modes_and_aliasing(self):
    s, k, vals, vecs, apply_s, apply_k, aliases = lean_case()
    for lean in (False, True):
        first = vecs[:, 0].copy()
        warm = vecs[:, 0] + 1e-6 * vecs[:, 1]
        warm_saved = warm.copy()
        first_saved = first.copy()
        if lean:
            with self.assertRaises(ValueError):
                solve(warm.copy(), apply_s, apply_k, .37, lean=True)
        result = solve(warm, apply_s, apply_k, .37, tol=4e-12,
                       max_newton=15, max_cg=100,
                       take_ownership=lean, lean=lean)
        self.assertEqual(result.status, "converged", result)
        self.assertLess(result.physical_residual, 4e-12)
        self.assertLess(abs(result.decay - vals[0]), 2e-10)
        self.assertTrue(np.array_equal(first, first_saved))
        if not lean:
            self.assertTrue(np.array_equal(warm, warm_saved))
        else:
            self.assertFalse(np.array_equal(warm, warm_saved))

        neighbor = vecs[:, 1] + 1e-10 * vecs[:, 0]
        neighbor_saved = neighbor.copy()
        neighbor_result = solve(neighbor, apply_s, apply_k, .37,
                                verified_first=first, tol=1e-11,
                                max_newton=15, max_cg=100,
                                take_ownership=lean, lean=lean)
        self.assertEqual(neighbor_result.status, "converged", neighbor_result)
        self.assertLess(neighbor_result.physical_residual, 1e-11)
        self.assertLess(abs(neighbor_result.decay - vals[1]), 2e-9)
        self.assertLess(abs(np.dot(neighbor_result.x, s @ first)), 2e-9)
        original = .37 * k @ (s @ neighbor_result.x)
        original += (neighbor_result.decay - 1.0) * neighbor_result.x
        self.assertLess(np.linalg.norm(original), 1e-11)
        self.assertTrue(np.array_equal(first, first_saved))
        if not lean:
            self.assertTrue(np.array_equal(neighbor, neighbor_saved))
        else:
            self.assertFalse(np.array_equal(neighbor, neighbor_saved))
    self.assertTrue(any(aliases))


  def test_odd_fourier_operator(self):
    n = 9
    grid = np.arange(n, dtype=float)
    diag = 1.2 + .1*np.cos(2*np.pi*grid/n)
    kernel = np.array([.5, .15, .03, .01, .02, .02, .01, .03, .15])
    def ms(v, out=None):
        y = diag*v
        if out is None: return y
        out[:] = y; return out
    def ak(v, out=None):
        y = np.fft.ifft(np.fft.fft(kernel)*np.fft.fft(v)).real
        if out is None: return y
        out[:] = y; return out
    # This is the odd shifted Fourier contract used by angular_krylov: no even-grid assumption.
    s = np.diag(diag)
    fourier = np.column_stack([np.fft.ifft(np.fft.fft(kernel)*np.fft.fft(np.eye(n)[:, i])).real
                               for i in range(n)])
    mat = s - .11*s @ fourier @ s
    values, vectors = eigh(mat, s)
    result = solve(vectors[:, 0] + .005*vectors[:, 1], ms, ak, .11,
                   tol=4e-12, max_newton=15, max_cg=80)
    self.assertEqual(result.status, "converged", result)
    self.assertLess(abs(result.decay-values[0]), 2e-9)
    self.assertLess(result.physical_residual, 4e-12)


  def test_initial_decay_cap_repairs_indefinite_first_tangent(self):
    decay = np.array([0.1, 0.1001, 2.0, 3.0, 4.0])
    kdiag = 1.0 - decay

    def multiply_s(value, out=None):
        if out is None:
            return value.copy()
        out[:] = value
        return out

    def apply_k(value, out=None):
        if out is None:
            return kdiag * value
        for i in range(value.size):
            out[i] = kdiag[i] * value[i]
        return out

    uncapped = solve(np.array([1.0, 0.0, 2.0, 0.0, 0.0]),
                     multiply_s, apply_k, 1.0,
                     take_ownership=True, lean=True,
                     max_newton=12, max_cg=100)
    self.assertEqual(uncapped.status, "cg_breakdown")
    self.assertEqual(uncapped.cg_iterations, 0)
    self.assertGreater(uncapped.physical_residual, 1e-2)

    capped_seed = np.array([1.0, 0.0, 2.0, 0.0, 0.0])
    capped = solve(capped_seed, multiply_s, apply_k, 1.0,
                   take_ownership=True, lean=True,
                   initial_decay_cap=0.05, max_newton=12, max_cg=100)
    self.assertEqual(capped.status, "converged", capped)
    self.assertLess(capped.physical_residual, 4e-12)
    self.assertLess(abs(capped.decay - decay[0]), 4e-12)
    self.assertGreater(capped.cg_iterations, 0)

    for invalid in (-1.0, float("nan"), float("inf")):
        with self.assertRaises(ValueError):
            solve(np.ones(5), multiply_s, apply_k, 1.0,
                  initial_decay_cap=invalid)
    with self.assertRaises(ValueError):
        solve(np.ones(5), multiply_s, apply_k, 1.0,
              lean=True, initial_decay_cap=0.05)


  def test_pause_polling(self):
    state = [False]
    def ms(v, out=None):
        if out is None: return v.copy()
        out[:] = v; return out
    def ak(v, out=None):
        if out is None: return v.copy()
        out[:] = v; return out
    try:
        solve(np.ones(4), ms, ak, .1, max_newton=2,
              pause_check=lambda: state[0])
    except PauseRequested:
        return
    # Flip during the first callback to ensure every action is polled.
    calls = [0]
    def pause():
        calls[0] += 1
        return calls[0] > 3
    try:
        solve(np.ones(4), ms, ak, .1, max_newton=2, pause_check=pause)
    except PauseRequested:
        return
    self.fail("pause was not observed")

  def test_restarted_journal_first_deflated_and_validation(self):
    s, k, vals, vecs, apply_s, apply_k, aliases = lean_case()
    identity = {"operator": "dense-test", "order": 17, "seed": 124}
    path = self.journal_path("first")
    seed = vecs[:, 0] + 1e-4 * vecs[:, 1]
    calls = [0]
    def interrupt():
        calls[0] += 1
        return calls[0] > 15
    try:
        with self.assertRaises(PauseRequested):
            solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True, lean=True,
                  max_newton=12, max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=1,
                  pause_check=interrupt)
        foreign = path / "foreign-generation-0000000000000000001"
        foreign.mkdir()
        (foreign / "keep.txt").write_text("foreign", encoding="utf-8")
        malformed = path / "generation-not-owned"
        malformed.mkdir()
        (malformed / "keep.txt").write_text("foreign", encoding="utf-8")
        # A stopped writer may leave an unpublished pointer on disk.
        (path / "latest.tmp").write_text("incomplete", encoding="utf-8")
        latest = json.loads((path / "latest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(latest["state"]["cg_iter_completed"], 2)
        delta_path = path / latest["state"]["delta_file"]
        self.assertTrue(np.any(np.load(delta_path, allow_pickle=False) != 0.0))
        with self.assertRaises(FileExistsError):
            solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True, lean=True,
                  max_newton=12, max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=1)
        resumed = solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True,
                        lean=True, max_newton=12, max_cg=100,
                        checkpoint_dir=path, checkpoint_identity=identity,
                        checkpoint_every=1, resume=True)
        direct = solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True,
                       lean=True, max_newton=12, max_cg=100)
        self.assertEqual(resumed.status, "converged", resumed)
        self.assertEqual(direct.status, "converged", direct)
        self.assertLess(resumed.physical_residual, 4e-12)
        self.assertLess(abs(resumed.decay - direct.decay), 1e-12)
        self.assertGreater(resumed.cg_iterations, 0)
        self.assertTrue(resumed.restarted)
        self.assertFalse(direct.restarted)
        self.assertTrue((foreign / "keep.txt").is_file())
        self.assertTrue((malformed / "keep.txt").is_file())
        self.assertEqual((path / "latest.tmp").read_text(encoding="utf-8"), "incomplete")
        tampered = json.loads((path / "latest.json").read_text(encoding="utf-8"))
        tampered["state"]["decay"] += 1.0
        tampered["state_hash"] = hashlib.sha256(
            json.dumps(tampered["state"], sort_keys=True, separators=(",", ":"),
                       allow_nan=False).encode("utf-8")).hexdigest()
        (path / "latest.json").write_text(json.dumps(tampered), encoding="utf-8")
        with self.assertRaises(ValueError):
            solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True, lean=True,
                  max_newton=12, max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=1, resume=True)
        with self.assertRaises(ValueError):
            solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True, lean=True,
                  max_newton=12, max_cg=100, checkpoint_dir=path,
                  checkpoint_identity={"operator": "wrong"}, checkpoint_every=1, resume=True)
        (path / "latest.json").write_text("not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            solve(seed.copy(), apply_s, apply_k, .37, take_ownership=True, lean=True,
                  max_newton=12, max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=1, resume=True)
    finally:
        self.clean_owned_tree(path)

    path = self.journal_path("deflated")
    neighbor = vecs[:, 1] + 2e-4 * vecs[:, 0]
    try:
        result = solve(neighbor.copy(), apply_s, apply_k, .37,
                       verified_first=vecs[:, 0], take_ownership=True, lean=True,
                       max_newton=12, max_cg=100, checkpoint_dir=path,
                       checkpoint_identity=identity, checkpoint_every=2)
        self.assertEqual(result.status, "converged", result)
        self.assertLess(result.physical_residual, 1e-11)
        self.assertLess(abs(np.dot(result.x, s @ vecs[:, 0])), 2e-9)
    finally:
        self.clean_owned_tree(path)

  def test_journal_arguments_and_budget_binding(self):
    _, _, _, vecs, _, _, apply_s, apply_k = dense_case(9)
    path = self.journal_path("args")
    try:
        with self.assertRaises(ValueError):
            solve(vecs[:, 0], apply_s, apply_k, .37, checkpoint_dir=path)
        with self.assertRaises(ValueError):
            solve(vecs[:, 0], apply_s, apply_k, .37, lean=True,
                  take_ownership=True, checkpoint_dir=path, checkpoint_every=0)
        with self.assertRaises(ValueError):
            solve(vecs[:, 0], apply_s, apply_k, .37, lean=True,
                  take_ownership=True, resume=True)
    finally:
        self.clean_owned_tree(path)

  def test_nonzero_mid_cg_resume_twice_with_decay_cap(self):
    n = 25
    sdiag = np.linspace(.85, 1.15, n)
    lam = np.linspace(.04, .90, n)
    kdiag = (1.0 - lam) / sdiag
    rng = np.random.default_rng(1246)
    warm = np.zeros(n)
    warm[1] = 1.0
    warm += .002 * rng.normal(size=n)
    first = np.zeros(n)
    first[0] = 1.0

    def multiply_s(value, out=None):
        if out is None:
            return sdiag * value
        out[:] = sdiag * value
        return out

    def apply_k(value, out=None):
        if out is None:
            return kdiag * value
        out[:] = kdiag * value
        return out

    path = self.journal_path("mid-cg")
    original_publish = core._CheckpointJournal.publish
    stops = [3, 6]
    published = []

    def interrupt_publish(journal, state, x, delta, *, base_new):
        original_publish(journal, state, x, delta, base_new=base_new)
        published.append((state["phase"], state["cg_iter_completed"]))
        if (stops and state["phase"] == "cg" and
                state["cg_iter_completed"] == stops[0]):
            stops.pop(0)
            raise PauseRequested("synthetic checkpoint interruption")

    core._CheckpointJournal.publish = interrupt_publish
    identity = {"operator": "diagonal-mid-cg", "order": n}
    try:
        with self.assertRaises(PauseRequested):
            solve(warm.copy(), multiply_s, apply_k, 1.0,
                  verified_first=first, take_ownership=True, lean=True,
                  initial_decay_cap=.03, cg_tol=1e-10, max_newton=8,
                  max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=3)
        with self.assertRaises(PauseRequested):
            solve(warm.copy(), multiply_s, apply_k, 1.0,
                  verified_first=first, take_ownership=True, lean=True,
                  initial_decay_cap=.03, cg_tol=1e-10, max_newton=8,
                  max_cg=100, checkpoint_dir=path,
                  checkpoint_identity=identity, checkpoint_every=3, resume=True)
        result = solve(warm.copy(), multiply_s, apply_k, 1.0,
                       verified_first=first, take_ownership=True, lean=True,
                       initial_decay_cap=.03, cg_tol=1e-10, max_newton=8,
                       max_cg=100, checkpoint_dir=path,
                       checkpoint_identity=identity, checkpoint_every=3,
                       resume=True)
        self.assertTrue(result.restarted)
        self.assertEqual(result.status, "converged", result)
        self.assertLess(result.physical_residual, 4e-12)
        self.assertLess(abs(result.decay - lam[1]), 2e-10)
        self.assertGreaterEqual(len(published), 4)
        self.assertIn(("cg", 3), published)
        self.assertIn(("cg", 6), published)
    finally:
        core._CheckpointJournal.publish = original_publish
        self.clean_owned_tree(path)
