import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("field_shell", HERE / "bressloff_spatial_field_shell.py")
field_shell = importlib.util.module_from_spec(spec); spec.loader.exec_module(field_shell)

class StreamingFieldShellTests(unittest.TestCase):
    def test_digest_gate_precedes_reading_data(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"test.json"
            p.write_bytes(b"invalid JSON")
            with self.assertRaisesRegex(ValueError, "report digest"):
                field_shell.verify_report_digests([p] * 3)

    def test_actual_drift_checked_against_source(self):
        stats = {"pairs": {"423_to_459": {"relative_to_finer": 0.1},
                           "459_to_495": {"relative_to_finer": 0.2}}}
        reports = [{}, {"relative_l2_to_n423": 0.1}, {"relative_l2_to_n459": 0.2}]
        field_shell.verify_relative_changes(stats, reports)
        for value in (0.201, float("nan"), None):
            stats["pairs"]["459_to_495"]["relative_to_finer"] = value
            with self.assertRaisesRegex(ValueError, "drift"):
                field_shell.verify_relative_changes(stats, reports)

    def test_real_memory_query_reports_peak(self):
        free, peak = field_shell._memory()
        self.assertGreater(free, 0)
        self.assertGreater(peak, 1024**2)
        with self.assertRaisesRegex(RuntimeError, "working-set"):
            field_shell.guard((), float("inf"), 0, 1)

    def test_odd_crop_and_known_retained_shell_signs(self):
        x = np.arange(7)[:, None]
        old = np.full((5, 5), 2.0); new = np.full((7, 7), 3.0) + np.cos(2*np.pi*3*x/7)
        got = field_shell.decompose_fourier(old, new, 5)
        self.assertGreater(got["common_drift_signed_energy"], 0)
        self.assertGreater(got["added_shell_squared"], 0)
        self.assertAlmostEqual(got["wide_drift_squared"], got["common_drift_squared"] + got["added_shell_squared"])
        with self.assertRaises(ValueError): field_shell.crop_center(np.zeros((6, 6)), 4)

    def test_single_plane_rejects_nonfinite_after_mmap_is_closed(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.npy"; data = np.zeros((5, 5, 1)); data[2, 2, 0] = np.nan; np.save(path, data)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                field_shell.plane_fft(path, 0, (), float("inf"), 0, 10**18)

    def test_report_controls_and_gate_are_strict(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "field.npy"; np.save(p, np.zeros((3, 3, 96))); digest = hashlib.sha256(p.read_bytes()).hexdigest()
            base = {"n":3,"m":96,"q":1.0,"mu":2.0,"bias":0.0,"output_sha256":digest,
                    "relative_l2_to_n423":7.0039558871e-5,"relative_l2_to_n459":5.7650982773e-5,
                    "fresh_map_validation":{"max":1e-12},"fine_residual_diagnostic":{"max":1e-12}}
            reports=[]
            for n in (423,459,495):
                r=dict(base); r["n"]=n; r["input_sha256"]=digest; q=Path(td)/f"bressloff-spatial-{n}.json"; q.write_text(__import__("json").dumps(r)); reports.append(q)
            with self.assertRaisesRegex(ValueError, "exact controls"):
                field_shell.validate_reports(reports, [p,p,p], (1.0,2.0,0.1))
            bad = dict(base, n=459, output_sha256="0" * 64)
            reports[1].write_text(__import__("json").dumps(bad))
            with self.assertRaisesRegex(ValueError, "output SHA"):
                field_shell.validate_reports(reports, [p,p,p])
            reports[1].write_text(__import__("json").dumps(dict(base, n=459)))
            base["fresh_map_validation"]={"max":1.1e-12}
            reports[0].write_text(__import__("json").dumps(dict(base,n=423)))
            with self.assertRaisesRegex(ValueError, "fresh_map_validation"):
                field_shell.validate_reports(reports, [p,p,p])

    def test_finer_field_denominator_is_not_old_field_denominator(self):
        old = np.ones((5, 5)); new = np.full((7, 7), 2.0)
        stats = {"p": {"common_drift_squared": 0.0, "added_shell_squared": 0.0,
                        "wide_drift_squared": 0.0, "finer_field_squared": 0.0}}
        field_shell._add_pair(stats, "p", np.fft.fftshift(np.fft.fft2(old, norm="forward")),
                               np.fft.fftshift(np.fft.fft2(new, norm="forward")), 5)
        self.assertNotEqual(stats["p"]["wide_drift_squared"], stats["p"]["finer_field_squared"])
        self.assertAlmostEqual(stats["p"]["wide_drift_squared"] ** .5 /
                               stats["p"]["finer_field_squared"] ** .5, 0.5)

    def test_bad_hash_pause_and_guard_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            marker = Path(td) / "PAUSE"; marker.write_text("")
            with self.assertRaisesRegex(RuntimeError, "PAUSE"):
                field_shell._pause((marker,))
        original = field_shell._memory
        try:
            field_shell._memory = lambda: (1, 1)
            with self.assertRaisesRegex(RuntimeError, "free-RAM"):
                field_shell.guard((), float("inf"), 2, 10)
        finally:
            field_shell._memory = original

if __name__ == "__main__": unittest.main()
