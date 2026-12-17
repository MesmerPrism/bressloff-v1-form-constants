import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

module_path = Path(__file__).with_name('bressloff_constrained_gains.py')
spec = importlib.util.spec_from_file_location('constrained_gains', module_path)
constrained_gains = importlib.util.module_from_spec(spec)
spec.loader.exec_module(constrained_gains)


class ConstrainedGainsTests(unittest.TestCase):
    def test_root_and_data_override_paths(self):
        root = Path('synthetic-root')
        paths = constrained_gains.study_paths(root, Path('scratch'))
        self.assertEqual(paths['raw_025'],
                         root / 'Figure38-connection' / 'forward-45-4.npy')
        self.assertEqual(
            paths['x0_100'],
            Path('scratch') / 'Figure38-125' / 'constrained_gains' / 'x0-e100.npy')

    def test_field_validation_rejects_shape_dtype_and_nonfinite(self):
        with self.assertRaises(ValueError):
            constrained_gains.validate_field(np.zeros((45, 45, 47)))
        with self.assertRaises(ValueError):
            constrained_gains.validate_field(np.zeros((45, 45, 48), dtype=np.float32))
        bad = np.zeros((45, 45, 48), dtype=np.float64)
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            constrained_gains.validate_field(bad)

    def test_wrong_gain_and_tampered_digest_are_rejected(self):
        with self.assertRaises(ValueError):
            constrained_gains.validate_gain_record({'gain': 0.06}, 0.10)
        with self.assertRaises(ValueError):
            constrained_gains.require_digest('0' * 64, '1' * 64)

    def test_inversion_and_normalized_projection(self):
        field = np.zeros((5, 5, 2))
        field[1, 2, 0] = 3
        inverted = constrained_gains.centered_inversion(field)
        self.assertEqual(inverted[4, 3, 0], 3)
        q = np.arange(8, dtype=float)
        q /= np.linalg.norm(q)
        self.assertAlmostEqual(np.dot(constrained_gains.project(q, q), q), 0.0)

    def test_synthetic_manifest_is_portable_and_finite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'field.npy'
            np.save(path, np.zeros((45, 45, 48), dtype=np.float64))
            row = constrained_gains.file_record(path, Path(folder))
            self.assertEqual(row['file'], 'field.npy')
            self.assertTrue(np.isfinite(row['size_bytes']))

    def test_online_and_replay_match_with_scratch_data_root(self):
        class FakePadded:
            def __init__(self, hexagon, samples, gain):
                self.h = hexagon
                self.n = hexagon.n
                self.mu = 1.0

            def rhs(self, field):
                return np.zeros_like(field)

        class FakeSolver:
            def __init__(self, hexagon):
                pass

        waves = np.zeros((3, 8), dtype=float)
        waves[0] = 1.0
        checker = np.array([[1.0, -1.0], [-1.0, 1.0]])
        waves[1] = np.repeat(checker.ravel(), 2)
        waves[2] = np.repeat(checker.ravel(), 2)

        class FakeHexagon:
            n = 2
            m = 2
            bias = 0.0

            def __init__(self, mode, n, m):
                self.waves = waves

        def fake_mode_rms(field):
            return float(np.linalg.norm(field))

        fake = SimpleNamespace(
            Padded=FakePadded,
            Hexagon=FakeHexagon,
            b=SimpleNamespace(
                Hexagon=FakeHexagon,
                Solver=FakeSolver,
                even=lambda value: value,
                mode_rms=fake_mode_rms,
            ),
            independent_rhs=lambda operator, field: np.zeros_like(field),
            correct=lambda operator, solver, seed: (seed, []),
        )
        old_shape = constrained_gains.FIELD_SHAPE
        old_digests = constrained_gains.RAW_DIGESTS.copy()
        try:
            constrained_gains.FIELD_SHAPE = (2, 2, 2)
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                raw = np.zeros((2, 2, 2), dtype=np.float64)
                raw[:, :, 0] = 0.001 + 0.2 * checker
                raw[:, :, 1] = 0.001 + 0.2 * checker
                raw_path = root / 'Figure38-connection' / 'forward-45-4.npy'
                raw_path.parent.mkdir(parents=True)
                np.save(raw_path, raw)
                raw100 = root / 'Figure38-connection' / 'forward-45-13.npy'
                np.save(raw100, raw)
                constrained_gains.RAW_DIGESTS = {
                    0.025: constrained_gains.digest(raw_path),
                    0.10: constrained_gains.digest(raw100),
                }
                scratch = root / 'scratch'
                online_report = root / 'online.json'
                replay_report = root / 'replay.json'
                constrained_gains.run_online(root, online_report, scratch, fake)
                constrained_gains.run_replay(root, replay_report, scratch, fake)
                self.assertEqual(online_report.read_bytes(),
                                 replay_report.read_bytes())
                online_bytes = online_report.read_bytes()
                self.assertNotIn(b'\r\n', online_bytes)
                online_json = json.loads(online_bytes)
                self.assertEqual(
                    online_json['reproducible_cli'],
                    'python tools/bressloff_constrained_gains.py '
                    '--root . --output '
                    'reports/bressloff-constrained-gains.json --replay',
                )
                online = json.loads(online_report.read_text())
                for row in online['rows']:
                    self.assertTrue(row['stored_file'].startswith(
                        'Figure38-125/constrained_gains/'))
        finally:
            constrained_gains.FIELD_SHAPE = old_shape
            constrained_gains.RAW_DIGESTS = old_digests

    def test_projected_operator_preserves_odd_and_q_complements(self):
        q = np.array([1.0, 0.0, 0.0, 0.0])
        def even(value):
            flat = value.ravel()
            return np.array([flat[0], 0.0, flat[2], 0.0]).reshape(value.shape)
        identity = lambda value: value
        odd = np.array([0.0, 1.0, 0.0, 0.0])
        self.assertTrue(np.array_equal(
            constrained_gains.projected_action(odd, q, (2, 2, 1), even,
                                                identity), odd))
        self.assertTrue(np.array_equal(
            constrained_gains.projected_action(q, q, (2, 2, 1), even,
                                                identity), q))

    def test_solve_x0_uses_manufactured_projected_gmres(self):
        target = np.array([[[0.0], [2.0]], [[2.0], [0.0]]])

        class FakePadded:
            n = 2
            mu = 1.0

            def __init__(self, hexagon, samples, gain):
                self.target = target

            def rhs(self, field):
                return field - self.target

            def lift(self, field):
                return field

            def derivative(self, field, slope):
                return field

        class FakeSolver:
            def __init__(self, hexagon):
                pass

            def preconditioner(self, mu, slope):
                return lambda value: value

        class FakeHexagon:
            n = 2
            bias = 0.0
            waves = np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ])

        fake = SimpleNamespace(
            Padded=FakePadded,
            b=SimpleNamespace(
                Solver=FakeSolver,
                even=lambda value: value,
                response=lambda operator, bias: (None, 0.0),
            ),
        )
        anchor = np.zeros((2, 2, 1), dtype=float)
        anchor[0, 0, 0] = 1.0
        import scipy.sparse.linalg
        with patch(
            'scipy.sparse.linalg.gmres',
            wraps=scipy.sparse.linalg.gmres,
        ) as gmres_spy:
            solved = constrained_gains.solve_x0(
                fake, FakeHexagon(), anchor, 0.025,
                pause_callback=lambda: None,
            )
        self.assertEqual(
            gmres_spy.call_args.kwargs['callback_type'], 'pr_norm'
        )
        self.assertTrue(np.allclose(solved, target))
        self.assertAlmostEqual(float(solved.ravel()[0]), 0.0)
        self.assertTrue(np.array_equal(
            constrained_gains.centered_inversion(solved), solved))


if __name__ == '__main__':
    unittest.main()
