import unittest
from oracle.ml.edge_pricing import black_scholes, crr
from oracle.ml.edge_tournament import replay

class PricingTests(unittest.TestCase):
    def test_known_price(self):
        self.assertAlmostEqual(black_scholes(100,100,1,.2,.05),10.45058,places=4)
    def test_convergence(self):
        for put in (False,True):
            self.assertAlmostEqual(crr(100,100,1,.2,.05,put=put,american=False,steps=500),
                                   black_scholes(100,100,1,.2,.05,put=put),delta=.01)
    def test_american(self):
        self.assertGreaterEqual(crr(80,100,1,.2,.05,put=True),20)
    def test_expiry(self):
        self.assertEqual(crr(90,100,0,.2,put=True),10)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            crr(100,100,1,-.2)

class ReplayTests(unittest.TestCase):
    def test_cost_and_abstention(self):
        rows=[dict(candidate_id="a",session="2026-01-02",entry_ask=1,
                   exit_bid=1.2,scores={"control":1.04,"crr":1.01})]
        base=replay(rows)["models"]
        self.assertAlmostEqual(base["control"]["net_pnl"],16.7)
        self.assertEqual(base["crr"]["trades"],0)
        self.assertEqual(replay(rows,friction=1.5)["models"]["control"]["trades"],0)
        self.assertFalse(base["control"]["promotion_eligible"])
        with self.assertRaises(ValueError):
            replay(rows*2)
