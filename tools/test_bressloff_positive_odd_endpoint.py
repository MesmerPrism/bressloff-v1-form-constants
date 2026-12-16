import importlib.util
import unittest
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "bressloff_positive_odd_endpoint.py"


def load_module():
    spec = importlib.util.spec_from_file_location("positive_odd_endpoint", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import bressloff_positive_odd_extension
    module._CONTROL = bressloff_positive_odd_extension
    return module


class EndpointTests(unittest.TestCase):
    def test_endpoint_schedule_and_anchor_assignment(self):
        module = load_module()
        self.assertEqual(module.TARGETS, [0.09, 0.095, 0.10])
        prior = [{"rate": -0.006761007214567839, "exchange_correlation": 1.0},
                 {"rate": -0.004424402291998499, "exchange_correlation": -1.0}]
        current = [{"rate": -0.0044, "exchange_correlation": -1.0},
                   {"rate": -0.0068, "exchange_correlation": 1.0}]
        assignment = module.anchor_assignment(prior, current)
        self.assertEqual(assignment["permutation"], [1, 0])
        self.assertTrue(assignment["accepted"])

    def test_anchor_rate_guard_requires_two_percent_and_matching_signs(self):
        module = load_module()
        accepted = module.anchor_rate_guard(
            [-0.006666572502193158, -0.004370446812658968],
            module.PRIOR_RATES,
            module.PRIOR_EXCHANGE_SIGNS,
            [1, -1],
        )
        self.assertTrue(accepted["accepted"])
        self.assertLess(max(accepted["relative_deviations"]), 0.02)
        rejected = module.anchor_rate_guard(
            [-0.006666572502193158, -0.004370446812658968],
            module.PRIOR_RATES,
            module.PRIOR_EXCHANGE_SIGNS,
            [-1, 1],
        )
        self.assertFalse(rejected["accepted"])

    def test_memory_parser_is_platform_neutral(self):
        module = load_module()
        self.assertAlmostEqual(module.memory_gib_from_kib("4194304\n"), 4.0)
        with self.assertRaises(ValueError):
            module.memory_gib_from_kib("not-a-number")

    def test_fourier_padding_preserves_constant_field_and_shape(self):
        module = load_module()
        field = np.ones((63, 63, 2))
        padded = module.centered_fourier_pad(field, 81)
        self.assertEqual(padded.shape, (81, 81, 2))
        self.assertTrue(np.allclose(padded, 1.0, atol=1e-12))
