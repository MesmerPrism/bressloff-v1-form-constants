import unittest

import bressloff_longwave_plot as plot


class PlotTest(unittest.TestCase):
    def test_scale_and_sign(self):
        rows=plot.rows(dict(comparisons=[dict(n=99,d=128,i=1,j=0,degrees=0,
            length_squared=1/16384,rate=-.01/16384,predicted=-.012/16384,relative_error=.2)],models=[]))
        self.assertEqual(len(rows),1)
        self.assertAlmostEqual(rows[0]["decay_per_squared_shift"],.01)
        self.assertAlmostEqual(rows[0]["predicted_decay_per_squared_shift"],.012)

    def test_all_data(self):
        data=plot.rows(plot.w.read("longwave"))
        self.assertEqual(len(data),56)
        self.assertEqual(sum(r["kind"]=="reflected" for r in data),2)
        self.assertEqual(sum(r["kind"]=="longer" for r in data),2)
        self.assertEqual(sum(r["kind"]=="peak" for r in data),2)
        self.assertEqual(sum(r["kind"]=="orientation" for r in data),2)
        for r in data:
            self.assertAlmostEqual(r["predicted_decay_per_squared_shift"]/
                                   r["decay_per_squared_shift"],r["predicted"]/r["rate"])
