import unittest
from mean_reversion_replay import Bar,replay,compare

class ReplayTests(unittest.TestCase):
    def test_next_open(self):
        bars=[Bar("01",99,100,90,99),Bar("02",99,100,90,90),
              Bar("03",92,103,90,102),Bar("04",101,103,99,102)]
        r=replay(bars,"williams",0,0)
        self.assertEqual(r["trades"][0]["entry"],"03")
        self.assertEqual(r["trades"][0]["exit"],"04")
        self.assertAlmostEqual(r["net"],5000*(101-92)/92)
        self.assertEqual(r["promotion"],"BLOCK")
    def test_no_future_fill(self):
        bars=[Bar("01",99,100,90,99),Bar("02",99,100,90,90)]
        self.assertEqual(replay(bars,"williams")["trades"],[])
    def test_order(self):
        b=Bar("01",1,1,1,1)
        with self.assertRaises(ValueError):
            replay([b,b],"triple")
    def test_matrix(self):
        self.assertEqual(len(compare([])),9)
