import json
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import bressloff_spatial_modes_495 as adapter


class SpatialModes495PreparationTests(unittest.TestCase):
    def test_sidecar_transfer_contract(self):
        with mock.patch.object(adapter, "sha256", return_value="a" * 64):
            for label, mode in (("first", "first"), ("deflated neighbor", "neighbor")):
                report = adapter._common("converged", "field.npy", "warm.npy", {}, label, True)
                self.assertEqual(report["phase"], mode)
                self.assertEqual(report["kind"], mode)
                for flag in ("calibration_claim_allowed", "stability_claim_allowed"):
                    self.assertIs(report["false_claim_flags"][flag], False)
                    self.assertIs(report[flag], False)

    def test_contract(self):
        contract = adapter.preparation_contract()
        self.assertEqual((contract["n"], contract["m"], contract["p"]), (495, 96, 1485))
        self.assertEqual(contract["warm_n"], 459)
        self.assertEqual(contract["aperture_nodes"], 4698)
        self.assertFalse(contract["calibration_claim_allowed"])
        self.assertFalse(contract["stability_claim_allowed"])

    def test_parameters_are_exact(self):
        self.assertEqual(adapter.schedule_nodes(), 4698)
        self.assertNotEqual(tuple(adapter.SHIFT), (0.0, 0.0))
        with self.assertRaises(ValueError):
            adapter.validate_parameters(shift=(0.0, adapter.SHIFT[1]))
        with self.assertRaises(ValueError):
            adapter._bounded_seconds(7200.1)

    def test_cli_is_bounded_and_portable(self):
        parser = adapter.build_parser()
        args = parser.parse_args(["--first", "--input", "field.npy", "--warm", "warm.npy",
                                  "--out", "first-495.npy", "--report", "first-495.json",
                                  "--max-seconds", "7200"])
        self.assertTrue(args.first)
        self.assertEqual(args.max_seconds, 7200.0)
        self.assertTrue(adapter.preparation_contract()["reproducible_cli"].startswith("python tools/"))
        newton = parser.parse_args(["--first", "--newton", "--status", "status.json", "--report", "x.json"])
        self.assertTrue(newton.newton)
        self.assertEqual(newton.status, Path("status.json"))
        lean = parser.parse_args(["--first", "--newton", "--lean", "--report", "x.json"])
        self.assertTrue(lean.lean and lean.newton)
        checkpoint = parser.parse_args(["--first", "--newton", "--lean", "--checkpoint-dir", "checkpoints",
                                        "--checkpoint-every", "7", "--resume", "--report", "x.json"])
        self.assertEqual((checkpoint.checkpoint_dir, checkpoint.checkpoint_every, checkpoint.resume),
                         (Path("checkpoints"), 7, True))
        with self.assertRaises(SystemExit):
            adapter.main(["--first", "--lean", "--report", "x.json"])
        with self.assertRaises(SystemExit):
            adapter.main(["--assemble", "modes", "--checkpoint-dir", "checkpoints", "--report", "x.json"])
        with self.assertRaises(SystemExit):
            adapter.main(["--first", "--newton", "--lean", "--resume", "--report", "x.json"])
        with self.assertRaises(SystemExit):
            adapter.main(["--first", "--newton", "--lean", "--checkpoint-every", "32", "--report", "x.json"])

    def test_checkpoint_identity_is_portable_and_complete(self):
        with mock.patch.object(adapter, "sha256", return_value="a" * 64):
            identity = adapter._checkpoint_identity("neighbor", Path("field.npy"), Path("warm.npy"),
                                                   Path("first.npy"), 2.5e-6, True)
        encoded = json.dumps(identity, allow_nan=False)
        self.assertNotIn("field.npy", encoded.split('"name":')[0])
        self.assertEqual(identity["schema"], "bressloff-spatial-modes-495-newton-checkpoint-v1")
        self.assertEqual(identity["field"]["name"], "Figure38-124/spatial_495/m96-495.npy")
        self.assertEqual(identity["first"]["name"], "Figure38-124/spatial_modes_495/first-495.npy")
        self.assertEqual(identity["initial_decay_cap"], 2.5e-6)
        self.assertEqual(identity["independent_target"], adapter.INDEPENDENT_TARGET)
        self.assertNotIn("directory_name", identity)

    def test_lean_memory_contract_is_isolated_and_neighbor_has_eight_slots(self):
        first_required, first = adapter._lean_required_free_bytes(False)
        neighbor_required, neighbor = adapter._lean_required_free_bytes(True)
        self.assertEqual(first["live_vector_slots"], 6)
        self.assertEqual(neighbor["live_vector_slots"], 8)
        self.assertGreaterEqual(first_required, 3 * 2**30)
        self.assertGreaterEqual(neighbor_required, 3 * 2**30)
        self.assertIn("take_ownership", first["ownership"])

    def test_initial_decay_cap_is_bound_to_verified_warm_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            warm = root / "Figure38-122" / "spatial_modes_459" / "first-459.npy"
            warm.parent.mkdir(parents=True)
            np.save(warm, np.array([1.0]), allow_pickle=False)
            report = adapter._read(adapter.REPO_ROOT / "reports/bressloff-spatial-modes-459.json")
            pair = report["first"]["eigenpair"]
            pair["vector_sha256"] = adapter.sha256(warm)
            with mock.patch.object(adapter, "_study_root", return_value=root), \
                    mock.patch.object(adapter, "_read", return_value=report):
                cap = adapter.initial_decay_cap_from_warm("first")
                self.assertEqual(cap, -pair["shifted_rate"])
                self.assertTrue(np.isfinite(cap) and cap > 0.0)
                np.save(warm, np.array([2.0]), allow_pickle=False)
                with self.assertRaisesRegex(ValueError, "not bound"):
                    adapter.initial_decay_cap_from_warm("first")

    def test_lean_memory_uses_byte_estimate_and_live_stream_during_projection(self):
        import bressloff_spatial_stream as stream
        with mock.patch.object(stream, "memory_estimate", return_value=880 * 2**20):
            gate, estimate = adapter._lean_required_free_bytes(True)
        self.assertEqual(estimate["operator_bytes"], 880 * 2**20)
        self.assertGreaterEqual(estimate["overlap_projection_peak_bytes"],
                                8 * estimate["vector_bytes_each"] + estimate["operator_bytes"])
        self.assertGreaterEqual(gate, 3 * 2**30 + 160 * 2**20 +
                                estimate["overlap_projection_peak_bytes"])

    def test_newton_bridge_passes_kernel_mu_as_one_and_translates_rate(self):
        calls = {}
        class FakeStream:
            shape = (2, 2, 1)
            local = diagonal = None
            def __init__(self, field, order, guard):
                calls["order"] = order
            def multiply(self, value, out=None):
                calls["multiply"] = True
                if out is not None and np.asarray(out).shape != self.shape:
                    raise AssertionError("stream multiply requires shaped out")
                target = np.ones(self.shape) if out is None else out
                target[...] = np.asarray(value).reshape(self.shape) * 2.0
                return target
            def kernel(self, value, out=None):
                calls["kernel"] = True
                if out is not None and np.asarray(out).shape != self.shape:
                    raise AssertionError("stream kernel requires shaped out")
                target = np.ones(self.shape) if out is None else out
                target[...] = np.asarray(value).reshape(self.shape) * 3.0
                return target
        def fake_solve(warm, multiply, apply_k, mu, **kwargs):
            calls["mu"] = mu
            calls["solve_kwargs"] = kwargs
            probe = np.full(4, 0.5, dtype=np.float64); out = np.empty_like(probe)
            self.assertIs(multiply(probe, out=out), out)
            self.assertIs(apply_k(probe, out=out), out)
            return SimpleNamespace(status="converged", x=probe, rate=0.25, physical_residual=0.0,
                                   norm_error=0.0, newton_iterations=1, cg_iterations=2,
                                   elapsed_seconds=0.01, curvature_breakdowns=0, actions=2)
        fake_newton = SimpleNamespace(solve=fake_solve)
        fake_stream = SimpleNamespace(StreamedKrylov=FakeStream)
        field = np.zeros((2, 2, 1), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(adapter, "_newton_modules", return_value=(fake_newton, fake_stream)), \
             mock.patch.object(adapter, "_newton_required_free_bytes", return_value=(0, {})), \
             mock.patch.object(adapter, "_lean_required_free_bytes", return_value=(0, {})), \
             mock.patch.object(adapter, "_free_physical_memory", return_value=10 * 2**30), \
             mock.patch.object(adapter, "_pause_and_memory"), mock.patch.object(adapter, "_pause_paths", return_value=()), \
             mock.patch.object(adapter, "validate_field", side_effect=[field, field]), \
             mock.patch.object(adapter, "validate_warm", return_value=np.zeros((2, 2, 1))), \
             mock.patch.object(adapter.solver, "centered_fourier_pad", return_value=np.full((2, 2, 1), 0.5)), \
             mock.patch.object(adapter, "_independent_verify", return_value={"physical_residual": 0.0, "metric_residual": 0.0}) as verify, \
             mock.patch.object(adapter, "_guarded_independent", side_effect=AssertionError("legacy verifier used")), \
             mock.patch.object(adapter, "initial_decay_cap_from_warm", return_value=1.0), \
             mock.patch.object(adapter, "_common", return_value={"status": "converged"}), \
             mock.patch.object(adapter, "sha256", return_value="synthetic-sha"), \
             mock.patch.object(adapter, "_write", side_effect=lambda document, path: document), \
             mock.patch.object(np, "save"):
            result = adapter._run_newton("first", Path(directory) / "field.npy", Path(directory) / "warm.npy",
                                        Path(directory) / "out.npy", Path(directory) / "report.json", max_seconds=60, lean=True,
                                        initial_decay_cap_from_warm_flag=True,
                                        checkpoint_dir=Path(directory) / "checkpoints", checkpoint_every=7, resume=True)
        self.assertEqual(calls["mu"], 1.0)
        self.assertTrue(calls["multiply"] and calls["kernel"])
        self.assertTrue(calls["solve_kwargs"]["take_ownership"])
        self.assertTrue(calls["solve_kwargs"]["lean"])
        self.assertTrue(np.isfinite(calls["solve_kwargs"]["initial_decay_cap"]))
        self.assertEqual(calls["solve_kwargs"]["checkpoint_every"], 7)
        self.assertTrue(calls["solve_kwargs"]["resume"])
        self.assertEqual(calls["solve_kwargs"]["checkpoint_identity"]["mode"], "first")
        self.assertNotIn("C:\\", json.dumps(calls["solve_kwargs"]["checkpoint_identity"]))
        verify.assert_called_once()
        self.assertEqual(result["operator"], "StreamedKrylov S.multiply/kernel; kernel includes mu; Newton called with mu=1.0")

    def test_newton_bad_full_solve_never_runs_expensive_independent_check_or_saves(self):
        class FakeStream:
            shape = (2, 2, 1); local = diagonal = None
            def __init__(self, field, order, guard): pass
            def multiply(self, value, out=None):
                target = np.asarray(value).reshape(self.shape) if out is None else out
                target[...] = np.asarray(value).reshape(self.shape)
                return target
            def kernel(self, value, out=None): return self.multiply(value, out)
        def fake_solve(*args, **kwargs):
            return SimpleNamespace(status="failed", x=np.full(4, .5), rate=0.0,
                                   physical_residual=1e-5, norm_error=0.0)
        field = np.zeros((adapter.N, adapter.N, adapter.M), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(adapter, "_newton_modules", return_value=(SimpleNamespace(solve=fake_solve), SimpleNamespace(StreamedKrylov=FakeStream))), \
             mock.patch.object(adapter, "_newton_required_free_bytes", return_value=(0, {})), mock.patch.object(adapter, "_free_physical_memory", return_value=10 * 2**30), \
             mock.patch.object(adapter, "_pause_and_memory"), mock.patch.object(adapter, "_pause_paths", return_value=()), \
             mock.patch.object(adapter, "validate_field", return_value=field), mock.patch.object(adapter, "validate_warm", return_value=np.zeros((adapter.WARM_N, adapter.WARM_N, adapter.M))), \
             mock.patch.object(adapter.solver, "centered_fourier_pad", return_value=np.full(4, .5)), \
             mock.patch.object(adapter.angular_krylov, "verify_vector") as verify, mock.patch.object(np, "save") as save, \
             mock.patch.object(adapter, "_common", return_value={"status": "failed_newton_validation"}), mock.patch.object(adapter, "_write", side_effect=lambda document, path: document):
            result = adapter._run_newton("first", Path(directory) / "field.npy", Path(directory) / "warm.npy",
                                        Path(directory) / "out.npy", Path(directory) / "report.json", max_seconds=60)
        verify.assert_not_called()
        save.assert_not_called()
        self.assertEqual(result["status"], "failed_newton_validation")

    def test_newton_neighbor_uses_flat_verified_first_and_same_stream_projection(self):
        calls = {}
        class FakeStream:
            shape = (2, 2, 1); local = diagonal = None
            def __init__(self, field, order, guard): calls["order"] = order
            def multiply(self, value, out=None):
                target = np.asarray(value).reshape(self.shape) if out is None else np.asarray(out).reshape(self.shape)
                target[...] = np.asarray(value).reshape(self.shape)
                return out if out is not None else target
            def kernel(self, value, out=None): return self.multiply(value, out)
        saved = np.full(4, .5)
        vector = np.array([.5, -.5, .5, -.5])
        def fake_solve(warm, multiply, apply_k, mu, verified_first, **kwargs):
            calls["verified_first"] = verified_first
            return SimpleNamespace(status="converged", x=vector, rate=0.0,
                                   physical_residual=0.0, norm_error=0.0)
        field = np.zeros((adapter.N, adapter.N, adapter.M), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(adapter, "_newton_modules", return_value=(SimpleNamespace(solve=fake_solve), SimpleNamespace(StreamedKrylov=FakeStream))), \
             mock.patch.object(adapter, "_newton_required_free_bytes", return_value=(0, {})), mock.patch.object(adapter, "_free_physical_memory", return_value=10 * 2**30), \
             mock.patch.object(adapter, "_pause_and_memory"), mock.patch.object(adapter, "_pause_paths", return_value=()), \
             mock.patch.object(adapter, "validate_field", side_effect=[field, field]), mock.patch.object(adapter, "validate_warm", return_value=np.zeros((adapter.WARM_N, adapter.WARM_N, adapter.M))), \
             mock.patch.object(adapter, "_bind_verified_first"), mock.patch.object(adapter, "_validate_vector", return_value=saved), \
             mock.patch.object(adapter.solver, "centered_fourier_pad", return_value=np.full(4, .5)), \
             mock.patch.object(adapter.angular_krylov, "verify_vector", return_value={"physical_residual": 0.0, "metric_residual": 0.0}) as verify, \
             mock.patch.object(adapter, "_common", return_value={"status": "converged"}), mock.patch.object(adapter, "sha256", return_value="synthetic-sha"), \
             mock.patch.object(adapter, "_write", side_effect=lambda document, path: document), mock.patch.object(np, "save"):
            result = adapter._run_newton("neighbor", Path(directory) / "field.npy", Path(directory) / "warm.npy",
                                        Path(directory) / "out.npy", Path(directory) / "report.json", max_seconds=60,
                                        saved_path=Path(directory) / "first-495.npy")
        np.testing.assert_array_equal(calls["verified_first"], saved.ravel())
        self.assertEqual(calls["order"], adapter.ORDER)
        verify.assert_called_once()
        self.assertEqual(result["status"], "converged")

    def test_field_and_warm_paths_are_required_but_no_solve_starts(self):
        with self.assertRaises(ValueError):
            adapter.validate_field("missing-field.npy")
        with self.assertRaises(ValueError):
            adapter.validate_warm("missing-warm.npy", "first")

    def test_nested_solver_configuration_applies_and_restores_on_exception(self):
        before = (adapter.solver.N, adapter.solver.M, adapter.solver.P,
                  adapter.solver.WARM_N, adapter.solver.ORDER,
                  adapter.solver._operator, adapter.solver._independent,
                  dict(adapter.angular_krylov.ORDERS))
        with self.assertRaises(RuntimeError):
            with adapter._solver_configuration():
                self.assertEqual((adapter.solver.N, adapter.solver.M, adapter.solver.P,
                                  adapter.solver.WARM_N, adapter.solver.ORDER),
                                 (495, 96, 1485, 459, 4698))
                self.assertEqual(adapter.angular_krylov.ORDERS[495], 4698)
                with adapter._solver_configuration():
                    self.assertIs(adapter.solver._operator, adapter._guarded_operator)
                    self.assertIs(adapter.solver._independent, adapter._guarded_independent)
                    self.assertEqual(adapter.angular_krylov.ORDERS[495], 4698)
                raise RuntimeError("restore probe")
        after = (adapter.solver.N, adapter.solver.M, adapter.solver.P,
                 adapter.solver.WARM_N, adapter.solver.ORDER,
                 adapter.solver._operator, adapter.solver._independent,
                 dict(adapter.angular_krylov.ORDERS))
        self.assertEqual(after, before)

    def test_operator_application_checks_pause_and_memory_guard(self):
        class Fake:
            max_seconds = 1.0
            shape = (2, 2)
            def apply(self, value): return value + 1
            def multiply(self, value): return value * 2
        calls = []
        with mock.patch.object(adapter, "_pause_and_memory", side_effect=lambda: calls.append(True)):
            guarded = adapter._GuardedOperator(Fake())
            np.testing.assert_array_equal(guarded.apply(np.array([1.0])), [2.0])
            np.testing.assert_array_equal(guarded.multiply(np.array([2.0])), [4.0])
        self.assertEqual(len(calls), 4)

    def test_compact_symbol_multiply_and_action_match_original_tiny(self):
        n = 2
        field = np.full((n, n, 96), 0.1, dtype=np.float64)
        value = np.random.default_rng(495).normal(size=(n, n, 96))
        prior_order = adapter.angular_krylov.ORDERS.get(n)
        adapter.angular_krylov.ORDERS[n] = int(adapter.continuum.schedule(adapter.Q, n)["nodes"])
        try:
            original = adapter.angular_krylov.AngularKrylov(field, max_seconds=60.0)
            compact = adapter._CompactAngularKrylov(field, max_seconds=60.0, batch=4)
            np.testing.assert_allclose(compact.toeplitz, original.toeplitz, rtol=2e-13, atol=2e-13)
            np.testing.assert_allclose(compact.multiply(value), original.multiply(value), rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(compact.action(value), original.action(value), rtol=2e-12, atol=2e-12)
            self.assertEqual(compact.toeplitz.dtype, np.dtype(np.complex128))
            other = np.random.default_rng(496).normal(size=value.shape)
            sx, sy = compact.multiply(value), compact.multiply(other)
            ax, ay = compact.apply(value.ravel()), compact.apply(other.ravel())
            self.assertLess(abs(np.vdot(value, sy) - np.vdot(other, sx)) /
                            max(abs(np.vdot(value, sy)), 1.0), 1e-12)
            self.assertLess(abs(np.vdot(value, compact.multiply(ay.reshape(compact.shape))) -
                                np.vdot(other, compact.multiply(ax.reshape(compact.shape)))) /
                            max(abs(np.vdot(value, compact.multiply(ay.reshape(compact.shape)))), 1.0), 1e-10)
        finally:
            if prior_order is None:
                adapter.angular_krylov.ORDERS.pop(n, None)
            else:
                adapter.angular_krylov.ORDERS[n] = prior_order

    def test_compact_parser_and_configuration_are_opt_in(self):
        parser = adapter.build_parser()
        args = parser.parse_args(["--first", "--compact", "--batch", "4", "--report", "x.json"])
        self.assertTrue(args.compact)
        with adapter._solver_configuration(compact=True, batch=4):
            self.assertIsNot(adapter.solver._operator, adapter._guarded_operator)
        self.assertIs(adapter.solver._operator, adapter._ORIGINAL_OPERATOR)

    def test_pause_marker_stops_before_operator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "Figure38-123").mkdir()
            (root / "Figure38-124").mkdir()
            (root / "Figure38-124" / "PAUSE").write_text("stop", encoding="utf-8")
            with mock.patch.object(adapter, "_study_root", return_value=root):
                with self.assertRaises(RuntimeError):
                    adapter._pause_and_memory()

    def _field_sidecar(self, root, inversion_max=0.0):
        field = root / "m96-495.npy"
        field.write_bytes(b"generated-test-field")
        prior = adapter._read(adapter.REPO_ROOT / "reports/bressloff-spatial-459.json")
        document = {
            "stationary_solve_performed": True, "n": 495, "m": 96, "p": 1485,
            "q": adapter.Q, "mu": adapter.MU, "bias": adapter.BIAS,
            "fine_diagnostic_p": 2475, "aperture_nodes": adapter.ORDER,
            "schedule": {"nodes": adapter.ORDER}, "input_sha256": prior["output_sha256"],
            "output_sha256": adapter.sha256(field), "fresh_map_validation": {"max": 1e-12},
            "fine_residual_diagnostic": {"max": 1e-12},
            "inversion_validation": {"max": inversion_max},
        }
        sidecar = root / "result.json"
        sidecar.write_text(json.dumps(document), encoding="utf-8")
        return field, sidecar

    def test_sidecar_rejects_negative_or_large_inversion(self):
        for value in (-1.0, 1.1e-12):
            with tempfile.TemporaryDirectory() as directory:
                with self.subTest(value=value):
                    field, sidecar = self._field_sidecar(Path(directory), value)
                    with self.assertRaises(ValueError):
                        adapter.validate_field_sidecar(sidecar, field)

    def test_real_stationary_sidecar_metadata_without_loading_field(self):
        sidecar = adapter.REPO_ROOT / "reports/bressloff-spatial-495.json"
        result = adapter.validate_stationary_metadata(
            sidecar,
            expected_output_sha="18b68ec0e51dd866de900945119effd4de1d0566ec26d4424ed3f68390817927",
        )
        self.assertEqual(result["n"], 495)
        self.assertEqual(result["aperture_nodes"], 4698)
        self.assertLessEqual(result["fine_residual_diagnostic"]["max"], 1e-12)
        self.assertEqual(result["inversion_validation"]["max"], 0.0)


if __name__ == "__main__":
    unittest.main()
