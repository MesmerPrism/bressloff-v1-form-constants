import importlib.util
import json
import tempfile
import unittest
from unittest import mock
from pathlib import Path
import numpy as np

MODULE = Path(__file__).with_name("bressloff_midpoint_segment.py")
SPEC = importlib.util.spec_from_file_location("midpoint_segment", MODULE)
midpoint_segment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(midpoint_segment)

class MidpointSegmentTests(unittest.TestCase):
    def test_translation_gauge_with_original_corrector_module(self):
        import bressloff_odd_compare as corrector
        import bressloff_odd_switch as switch
        x = np.random.default_rng(42).normal(size=(5, 5, 6))
        basis, _ = np.linalg.qr(switch._translations(x))
        y = x + 1e-4 * basis[:, 0].reshape(x.shape)
        measured = midpoint_segment.translation_gauge_residual(x, y, corrector)
        self.assertAlmostEqual(measured, 1e-4, places=14)

    def setUp(self):
        self.memory_guard = midpoint_segment.memory_guard
        midpoint_segment.memory_guard = lambda _minimum, _label: 8192.0

    def tearDown(self):
        midpoint_segment.memory_guard = self.memory_guard

    def test_memory_threshold_logic_is_mocked(self):
        with mock.patch.object(midpoint_segment, "available_memory_mib", return_value=4500.0):
            with self.assertRaises(MemoryError): self.memory_guard(4608, "startup")
            self.memory_guard(3072, "residual")

    def test_schedule_and_order_bound(self):
        gains = midpoint_segment.gain_schedule()
        self.assertEqual(len(gains), 5)
        self.assertTrue(all(a < b for a,b in zip(gains, gains[1:])))
        with self.assertRaises(ValueError): midpoint_segment.gain_schedule(count=3)

    def test_mock_corrector_full_five_point_assembly(self):
        gains = midpoint_segment.gain_schedule()
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            def correct(predictor, gain):
                calls.append(gain)
                return {"status":"converged", "field":predictor + gain,
                        "iterations":2, "gmres_codes":[0,0], "translation_gauge_residual":0.0}
            provenance = {"study_format":"test", "source_sha256":"seed", "seed_field_sha256":"seed", "target_gain":gains[0]}
            seed = np.ones((1,1,1), dtype=np.float64)
            fields, records = midpoint_segment.trace_fields(seed, gains, "ascending", correct, Path(directory), provenance, [], False)
            self.assertEqual(len(fields), 5); self.assertEqual(len(records), 5)
            self.assertEqual([row["index"] for row in records], list(range(5)))
            self.assertEqual([row["gain"] for row in records], list(gains))
            self.assertEqual(len(calls), 5)

    def test_corrupted_resume_and_noncontiguous_bound_rejected(self):
        gains = midpoint_segment.gain_schedule()
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory); seed = np.ones((1,1,1), dtype=np.float64)
            provenance = {"study_format":"test", "source_sha256":"seed", "seed_field_sha256":"seed", "target_gain":gains[0]}
            def correct(field, gain):
                return {"status":"converged", "field":field + gain, "iterations":1, "gmres_codes":[0], "translation_gauge_residual":0.0}
            midpoint_segment.trace_fields(seed, gains, "ascending", correct, directory, provenance, [], False)
            meta_path = directory / "ascending-02.json"
            meta = json.loads(meta_path.read_text()); meta["parent_field_sha256"] = "corrupt"; meta_path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError): midpoint_segment.trace_fields(seed, gains, "ascending", correct, directory, provenance, [], True)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory); provenance = {"study_format":"test", "source_sha256":"seed", "seed_field_sha256":"seed", "target_gain":gains[0]}
            np.save(directory / "ascending-03.npy", np.ones((1,1,1)))
            with self.assertRaises(ValueError): midpoint_segment.trace_fields(np.ones((1,1,1)), gains, "ascending", correct, directory, provenance, [], True)

if __name__ == "__main__": unittest.main()
