import unittest

from vhq import aggregate, DIMS


class VhqTests(unittest.TestCase):
    def test_paired_contrast(self):
        rows = [dict(pcode=str(i),condition=str(j),**{d:2+i+(j==3) for d in DIMS})
                for i in [1,2] for j in range(8)]
        r = aggregate(rows)
        self.assertEqual(r["geometric"]["difference_11_40"],1.)
        self.assertEqual(r["geometric"]["paired_ci95"],[1.,1.])
        for bad in [rows[:-1],rows+[rows[0]],rows+[dict(rows[0],condition="9")]]:
            with self.assertRaises(ValueError):
                aggregate(bad)
