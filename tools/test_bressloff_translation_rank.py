import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import bressloff_translation_rank as rank


class RankThreeTests(unittest.TestCase):
    def test_basis_and_t_only_e0(self):
        rng = np.random.default_rng(125)
        q, _ = np.linalg.qr(rng.normal(size=(8, 3)))
        v = rank.form_rank_basis(q)
        np.testing.assert_allclose(v.T @ v, np.eye(3), atol=1e-14)
        h = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        metrics = rank.basis_metrics(h, v)
        self.assertAlmostEqual(metrics["e0"], metrics["t_residual"], places=14)
        self.assertNotEqual(metrics["E"], metrics["e0"])
        self.assertAlmostEqual(metrics["ritz_max"], np.linalg.eigvalsh(v.T @ h @ v).max())

    def test_centered_difference_requires_nonzero_vector(self):
        diagonal = np.ones((2, 4, 3))
        vector = np.ones(12)
        with self.assertRaises(rank.ValidationError):
            rank.derivative_check(lambda _: vector, lambda _: np.zeros(12), diagonal, vector, 1e-3)

    def test_streamed_derivative_matches_dense(self):
        rng = np.random.default_rng(7)
        diagonal = rng.normal(size=(2, 5, 4))
        vector = rng.normal(size=(20, 3))
        s = np.diag(np.linspace(0.5, 1.5, 20))
        dense = rank.apply_hd(s, diagonal, vector, 0.7)
        streamed = rank.apply_hd_streamed(s, diagonal, vector, 0.7, 1)
        np.testing.assert_allclose(dense, streamed, atol=1e-14)

    def test_report_and_resume_contract(self):
        report = rank.preparation_report(Path('.'), Path('.'))
        self.assertEqual([x['n'] for x in report['cases']], [21, 27, 33])
        self.assertTrue(report['resume']['ordered_prefix_only'])
        self.assertFalse(report['production_eigensolve_run'])
        rank.validate_report(report)

    def test_text_hash_accepts_lf_and_crlf_but_rejects_data_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'report.json'
            lf = b'{"format":"test"}\n'
            crlf = lf.replace(b'\n', b'\r\n')
            expected = rank.normalized_crlf_sha256(path) if path.exists() else None
            path.write_bytes(crlf)
            expected = rank.sha256(path)
            path.write_bytes(lf)
            self.assertTrue(rank.text_hash_matches(path, expected))
            path.write_bytes(crlf)
            self.assertTrue(rank.text_hash_matches(path, expected))
            path.write_bytes(b'{"format":"changed"}\r\n')
            self.assertFalse(rank.text_hash_matches(path, expected))

    def test_corrupt_completed_metrics_are_rejected(self):
        report = rank.preparation_report()
        case = {
            'ordinal': 1, 'n': 21, 'm': 96, 'status': 'complete',
            'source': {'field': rank.SOURCE[21][0], 'report': rank.SOURCE[21][1],
                       'field_sha256': rank.SOURCE[21][2], 'report_sha256': rank.SOURCE[21][3],
                       'shape': rank.SOURCE[21][4]},
            'ritz_values_first_four': [0.0] * 4,
            'metrics': {'e0': 0.0, 't_residual': 0.0, 'E': 0.0, 'ritz_max': 0.0,
                        'V_orthonormality_error': 0.0, 'T_Z_cross_residual': 0.0,
                        'V_star_H0_V_max_abs': 0.0, 'T_star_H0_Z_max_abs': 0.0,
                        'two_mode_block': [[0.0, 0.0], [0.0, 0.0]],
                        'projected_block': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            'd': 0.0, 'projected_derivative_ZZ': [0.0, 0.0],
            'aperture_derivative_check': {'relative_error': 0.0, 'analytic_norm': 1.0,
                                          'centered_norm': 1.0, 'step': 1e-5},
        }
        report['cases'] = [case]
        case['metrics']['E'] = float('nan')
        with self.assertRaises(rank.ValidationError):
            rank.validate_resume(report)

    def test_execute_refuses_corrupt_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / 'reports' / 'rank.json'
            output.parent.mkdir()
            output.write_text('{', encoding='utf-8')
            with patch.object(rank, 'free_memory_bytes', return_value=8 * 1024**3):
                with self.assertRaises(rank.ValidationError):
                    rank.execute_report(root, root, output, root / 'Figure38-124' / 'PAUSE')

    def test_all_three_pause_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for number in (123, 124, 125):
                (root / f'Figure38-{number}').mkdir()
            self.assertFalse(rank.pause_requested(root / 'Figure38-124' / 'PAUSE'))
            (root / 'Figure38-125' / 'PAUSE').write_text('stop\n', encoding='utf-8')
            self.assertTrue(rank.pause_requested(root / 'Figure38-124' / 'PAUSE'))

    def test_mock_execute_resume_and_abort(self):
        def result(n):
            source = rank.SOURCE[n]
            return {
                'n': n,
                'm': 96,
                'status': 'complete',
                'source': {
                    'field': source[0],
                    'report': source[1],
                    'field_sha256': source[2],
                    'report_sha256': source[3],
                    'shape': source[4],
                },
                'ritz_values_first_four': [0.0] * 4,
                'metrics': {'e0': 0.0, 't_residual': 0.0, 'E': 0.0, 'ritz_max': 0.0,
                            'V_orthonormality_error': 0.0, 'T_Z_cross_residual': 0.0,
                            'V_star_H0_V_max_abs': 0.0, 'T_star_H0_Z_max_abs': 0.0,
                            'two_mode_block': [[0.0, 0.0], [0.0, 0.0]],
                            'projected_block': [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
                'd': 0.0,
                'projected_derivative_ZZ': [0.0, 0.0],
                'aperture_derivative_check': {'relative_error': 0.0, 'analytic_norm': 1.0,
                                              'centered_norm': 1.0, 'step': 1e-5},
                'adjoint_residual': 0.0,
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pause = root / 'Figure38-124' / 'PAUSE'
            output = root / 'reports' / 'rank.json'
            calls = []

            def aborting(study, repo, n, marker, timeout, floor):
                calls.append(n)
                if n == 27:
                    raise rank.AbortRequested('synthetic pause')
                return result(n)

            with patch.object(rank, 'free_memory_bytes', return_value=8 * 1024**3):
                partial = rank.execute_report(root, root, output, pause, analyzer=aborting)
            self.assertEqual(partial['status'], 'aborted_partial')
            self.assertEqual([case['n'] for case in partial['cases']], [21])
            self.assertEqual(calls, [21, 27])
            self.assertFalse(output.with_name(output.name + '.tmp').exists())

            resumed_calls = []

            def resuming(study, repo, n, marker, timeout, floor):
                resumed_calls.append(n)
                return result(n)

            with patch.object(rank, 'free_memory_bytes', return_value=8 * 1024**3):
                complete = rank.execute_report(root, root, output, pause, analyzer=resuming)
            self.assertEqual(complete['status'], 'complete')
            self.assertEqual([case['n'] for case in complete['cases']], [21, 27, 33])
            self.assertEqual(resumed_calls, [27, 33])

    def test_guarded_linear_operator_aborts_at_matvec(self):
        from scipy.sparse.linalg import LinearOperator

        state = rank.GuardState(Path('.'), float('inf'), 3.0)
        state.reason = 'synthetic timeout'
        base = LinearOperator((2, 2), matvec=lambda vector: vector, dtype=float)
        guarded = rank.GuardedLinearOperator(base, state)
        with self.assertRaises(rank.AbortRequested):
            guarded @ np.ones(2)


if __name__ == '__main__':
    unittest.main()
