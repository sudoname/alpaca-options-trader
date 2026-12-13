import unittest
from mean_reversion_research import signals

class TestSignals(unittest.TestCase):
    def test_warmup(self):
        self.assertFalse(signals([1],[1],[1])["triple_entry"])
    def test_williams(self):
        self.assertTrue(signals([100,100],[90,90],[99,90])["williams_entry"])
        self.assertTrue(signals([100,102],[90,90],[99,101])["williams_exit"])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            signals([1],[2],[1])
    def test_flat(self):
        self.assertFalse(any(signals([1]*200,[1]*200,[1]*200).values()))
