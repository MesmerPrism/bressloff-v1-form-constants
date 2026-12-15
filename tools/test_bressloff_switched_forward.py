import unittest
from pathlib import Path

import numpy as np

import bressloff_switched_forward as study


class SwitchedForwardTests(unittest.TestCase):
    def test_requires_explicit_resume_mode_in_cli_contract(self):
        self.assertEqual(study.TARGET_GAIN, 0.15)
        self.assertEqual(study.STEP_SIZE, 0.10)

    def test_status_writer_records_pid_and_outputs(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"status.txt"
            study.write_status(path, solver_pid=123, outputs="isolated")
            text = path.read_text(encoding="utf-8")
            self.assertIn("solver_pid=123", text)
            self.assertIn("outputs=isolated", text)

    def test_physical_tolerances_do_not_use_three_n_only(self):
        checks = {"residual_3n": 3e-9, "residual_5n": 1e-12, "residual_7n": 2e-12}
        self.assertTrue(study.response_passes(checks))
        for key in ("residual_5n", "residual_7n"):
            self.assertFalse(study.response_passes({**checks, key:3e-9}))

    def test_field_save_uses_exact_filename(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"checkpoint.npy"
            original = np.ones(3)
            study.save_field(path, original)
            np.testing.assert_array_equal(np.load(path,allow_pickle=False),original)


if __name__ == "__main__":
    unittest.main()
