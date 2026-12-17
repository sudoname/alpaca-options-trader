import unittest
from datetime import date
from structural_validation import PLAN,audit,partition,evaluate,dashboard


class Validation(unittest.TestCase):
    def test_splits(self):
        self.assertEqual(partition([date(y,1,1) for y in (2021,2022,2026,2027)])["holdout"],[3])
        self.assertRaises(ValueError,audit,{},{})

    def test_joint(self):
        family={k:[[(-1)**i*.001,0,-.001,0,1,1,1] for i in range(23)] for k in PLAN["arms"]}
        result=evaluate(family,"holdout")
        self.assertEqual(len(set(r["lower"] for r in result.values())),1)
        self.assertTrue(all(r["holm"]>=r["p"] for r in result.values()))
        self.assertIn("UNDERPOWERED",dashboard(result))
        self.assertRaises(ValueError,evaluate,{},"holdout")
