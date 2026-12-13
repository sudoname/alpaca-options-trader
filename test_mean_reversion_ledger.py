import tempfile
import unittest
from pathlib import Path
from mean_reversion_ledger import Ledger,decision_id
class LedgerTests(unittest.TestCase):
    def test_restart_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            p=str(Path(d)/"ledger.db")
            key=decision_id("triple","SPY","2026-01-01","abc")
            args=("triple","SPY","decision","2026-01-01",{"entry":True},key)
            self.assertTrue(Ledger(p).record(*args))
            self.assertFalse(Ledger(p).record(*args))
            with self.assertRaises(ValueError):
                Ledger(p).record(*args[:4],{"entry":False},key)
            self.assertEqual(Ledger(p).summary()[0]["count"],1)
