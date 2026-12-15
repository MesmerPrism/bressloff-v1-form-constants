import unittest

from bressloff_bandwidth_plot import comparisons


class ComparisonTests(unittest.TestCase):
    def test_orders_and_denominators(self):
        rows=comparisons()
        self.assertEqual(len(rows), 14)
        self.assertEqual([r["n"] for r in rows[:5]],[99,117,135,153,171])
        self.assertTrue(all(r["m"]==r["previous_m"]==48 for r in rows[:8]))
        self.assertTrue(all(r["n"]==r["previous_n"] for r in rows[8:]))
        self.assertEqual([r["m"] for r in rows[-3:]],[72,96,96])
        for r in rows:
            self.assertEqual(r["passed_field"],r["field_percent"]<=.1)
            self.assertEqual(r["p"],3*r["n"])
            self.assertEqual(r["previous_p"],3*r["previous_n"])
        self.assertAlmostEqual(rows[1]["field_percent"],.106154074,places=8)
        self.assertAlmostEqual(rows[2]["field_percent"],.079022995,places=8)
