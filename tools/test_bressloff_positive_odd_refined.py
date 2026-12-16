import importlib.util
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "bressloff_positive_odd_refined.py"


def load_module():
    spec = importlib.util.spec_from_file_location("positive_odd_refined", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._CONTROL = module.load_control(Path.cwd())
    return module


class RefinedOddTests(unittest.TestCase):
    def test_target_schedule_and_identity_assignment_are_refined(self):
        module = load_module()
        self.assertEqual(module.TARGETS, [0.06, 0.07, 0.08, 0.09, 0.10])
        previous = np.eye(2)
        current = np.array([[0.0, 1.0], [1.0, 0.0]])
        assignment = module.best_assignment(previous, current)
        self.assertEqual(assignment["permutation"], [1, 0])
        self.assertTrue(assignment["accepted"])

    def test_six_percent_anchor_uses_signs_and_one_percent_rate_agreement(self):
        module = load_module()
        prior = [{"rate": -0.008423856920840356, "exchange_correlation": 0.9994472380125058},
                 {"rate": -0.005796185810672316, "exchange_correlation": -0.9998327259419062}]
        current = [{"rate": -0.005790564310210411, "exchange_correlation": -0.9999681419300932},
                   {"rate": -0.008412111105646547, "exchange_correlation": 0.9999071248522028}]
        assignment = module.anchor_assignment(prior, current)
        self.assertEqual(assignment["permutation"], [1, 0])
        self.assertTrue(assignment["accepted"])
        self.assertEqual(assignment["prior_target_excess_gain"], 0.06)
        self.assertTrue(all(value <= 0.01 for value in assignment["rate_relative_errors"]))
        self.assertEqual(assignment["exchange_sign_matches"], [True, True])
        with self.assertRaises(ValueError):
            module.anchor_assignment(prior, [{"rate": 0.0, "exchange_correlation": 1.0}, current[1]])


    def test_fourier_padding_preserves_constant_field_and_shape(self):
        module = load_module()
        field = np.ones((45, 45, 2))
        padded = module.centered_fourier_pad(field, 63)
        self.assertEqual(padded.shape, (63, 63, 2))
        self.assertTrue(np.allclose(padded, 1.0, atol=1e-12))

    def test_wrong_exchange_signs_prevent_anchor_match(self):
        module = load_module()
        old = [{"rate": -.01, "exchange_correlation": 1.},
               {"rate": -.02, "exchange_correlation": -1.}]
        new = [dict(mode, exchange_correlation=1.) for mode in old]
        with self.assertRaises(ValueError):
            module.anchor_assignment(old, new)


if __name__ == "__main__":
    unittest.main()
