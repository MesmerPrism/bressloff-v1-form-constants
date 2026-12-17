import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("bressloff_midpoint_match.py")
SPEC = importlib.util.spec_from_file_location("bressloff_midpoint_match", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class MidpointMatchHelpersTest(unittest.TestCase):
    def test_wrap_phase_returns_principal_invariant_difference(self):
        self.assertAlmostEqual(MODULE.wrap_phase(2.0 * np.pi + 0.25), 0.25)
        self.assertAlmostEqual(MODULE.wrap_phase(-2.0 * np.pi - 0.25), -0.25)

    def test_angular_transfer_is_real_periodic_and_shape_preserving(self):
        source = np.arange(45 * 45 * 48, dtype=np.float64).reshape(45, 45, 48)
        transferred = MODULE.periodic_angular_transfer(source, 72)
        self.assertEqual(transferred.shape, (45, 45, 72))
        self.assertEqual(transferred.dtype, np.float64)
        self.assertTrue(np.isfinite(transferred).all())

    def test_source_descriptor_verifies_hash_shape_and_dtype(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "seed.npy"
            array = np.zeros((45, 45, 48), dtype=np.float64)
            np.save(path, array, allow_pickle=False)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            descriptor = MODULE.verify_source_descriptor(path, digest)
            self.assertEqual(descriptor["shape"], [45, 45, 48])
            self.assertEqual(descriptor["dtype"], "float64")

    def test_exclusive_save_rejects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.npy"
            MODULE.save_exclusive(path, np.zeros((2, 2), dtype=np.float64))
            with self.assertRaises(FileExistsError):
                MODULE.save_exclusive(path, np.zeros((2, 2), dtype=np.float64))

    def test_report_paths_are_portable_package_paths(self):
        self.assertEqual(MODULE.SOURCE_PACKAGE_PATH, "Figure38-connection/reverse-45-13.npy")
        self.assertEqual(MODULE.TARGET_PACKAGE_PATH, "Figure38-125/midpoint_extension/unaligned-24.npy")
        self.assertEqual(MODULE.OUTPUT_PACKAGE_PATH, "Figure38-125/midpoint_match/reverse-match.npy")

    def test_saved_report_contains_no_absolute_paths_or_marker_list(self):
        report_path = Path(__file__).parents[1] / "reports" / "bressloff-midpoint-match.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        encoded = json.dumps(report)
        self.assertNotIn("C:\\\\", encoded)
        self.assertNotIn("pause_markers", report)
        self.assertEqual(report["source"]["path"], MODULE.SOURCE_PACKAGE_PATH)
        self.assertEqual(report["target"]["path"], MODULE.TARGET_PACKAGE_PATH)
        self.assertEqual(report["output_field"]["path"], MODULE.OUTPUT_PACKAGE_PATH)


if __name__ == "__main__":
    unittest.main()
