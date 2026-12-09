import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from oracle.ml.edge_dataset import StructuralError, export_dataset

SYMBOL = "SPY261220C00600000"
DECISION_AT = datetime(2026, 12, 1, 15, 0, 0, tzinfo=timezone.utc)


def tick(ts, bid=1.0, ask=1.1, symbol=SYMBOL, age=0.5, captured=None, provenance="indicative_latest"):
    captured = captured if captured is not None else ts + timedelta(seconds=0.2)
    return {
        "ts": ts.isoformat(),
        "bid": bid,
        "ask": ask,
        "bid_size": 10.0,
        "ask_size": 10.0,
        "quote_age_s": age,
        "provenance": provenance,
        "symbol": symbol,
        "captured_at_utc": captured.isoformat(),
    }


def good_ticks():
    return [
        tick(DECISION_AT + timedelta(seconds=5)),
        tick(DECISION_AT + timedelta(minutes=60, seconds=10), bid=1.2, ask=1.3),
    ]


class ExportFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = os.path.join(self.tmp.name, "dataset.sqlite")
        self.ticks_dir = os.path.join(self.tmp.name, "ticks")
        self.out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(self.ticks_dir)

    def write_db(self, rows):
        con = sqlite3.connect(self.db)
        con.execute(
            "CREATE TABLE features (decision_id TEXT, symbol TEXT, underlying TEXT,"
            " session TEXT, as_of TEXT, kind TEXT, features_json TEXT)"
        )
        con.executemany("INSERT INTO features VALUES (?,?,?,?,?,?,?)", rows)
        con.commit()
        con.close()

    def write_ticks(self, ticks, symbol=SYMBOL):
        with open(os.path.join(self.ticks_dir, f"{symbol}.jsonl"), "w", newline="\n") as f:
            for t in ticks:
                f.write(json.dumps(t) + "\n")

    def row(self, decision_id="d1", symbol=SYMBOL, underlying="SPY", session="2026-12-01",
            as_of=None, kind="candidate"):
        as_of = as_of if as_of is not None else DECISION_AT.isoformat()
        return (decision_id, symbol, underlying, session, as_of, kind, json.dumps({"iv": 0.2}))

    def export(self, **kw):
        return export_dataset(self.db, self.ticks_dir, self.out_dir, "SPY", **kw)


class AcceptanceTests(ExportFixture):
    def test_accept_manifest_and_determinism(self):
        self.write_db([self.row()])
        self.write_ticks(good_ticks())
        manifest = self.export()
        self.assertEqual(manifest["counts"], {"scanned": 1, "accepted": 1, "rejected": {}})
        self.assertEqual(manifest["sessions"], {"2026-12-01": 1})
        self.assertEqual(manifest["date_range"], ["2026-12-01", "2026-12-01"])
        self.assertIn(SYMBOL, manifest["inputs"]["tick_files"])
        self.assertEqual(len(manifest["inputs"]["dataset_sqlite"]["sha256"]), 64)
        with open(manifest["outputs"]["inference"]["path"]) as f:
            inf = json.loads(f.read())
        with open(manifest["outputs"]["outcomes"]["path"]) as f:
            out = json.loads(f.read())
        # No outcome leakage into the inference dataset.
        for leaked in ("entry", "exit", "exit_policy", "bid", "ask", "pnl"):
            self.assertNotIn(leaked, inf)
        self.assertEqual(inf["contract"], {"underlying": "SPY", "expiration": "2026-12-20",
                                           "option_type": "call", "strike": 600.0})
        self.assertEqual(inf["feature_available_at"], inf["decision_at"])
        self.assertEqual(out["entry"]["classification"], "ok")
        self.assertEqual(out["exit"]["classification"], "ok")
        self.assertGreater(out["exit"]["event_at"], out["entry"]["event_at"])
        self.assertEqual(out["provenance"], "quote_proxy_indicative")
        # Deterministic re-export: identical output fingerprints.
        second = export_dataset(self.db, self.ticks_dir,
                                os.path.join(self.tmp.name, "out2"), "SPY")
        for name in ("inference", "outcomes"):
            self.assertEqual(manifest["outputs"][name]["sha256"],
                             second["outputs"][name]["sha256"])

    def test_entry_respects_latency(self):
        early = tick(DECISION_AT + timedelta(seconds=1))  # before decision + latency
        self.write_db([self.row()])
        self.write_ticks([early] + good_ticks())
        manifest = self.export(latency_s=2.0)
        with open(manifest["outputs"]["outcomes"]["path"]) as f:
            out = json.loads(f.read())
        self.assertEqual(out["entry"]["event_at"],
                         (DECISION_AT + timedelta(seconds=5)).isoformat())


class StructuralTests(ExportFixture):
    def test_duplicate_decision_id(self):
        self.write_db([self.row(), self.row()])
        self.write_ticks(good_ticks())
        with self.assertRaises(StructuralError):
            self.export()

    def test_future_availability(self):
        # Skew beyond the declared tolerance is corruption, not clock skew.
        bad = tick(DECISION_AT + timedelta(seconds=30),
                   captured=DECISION_AT + timedelta(seconds=5))
        self.write_db([self.row()])
        self.write_ticks([bad])
        with self.assertRaises(StructuralError):
            self.export(clock_skew_tolerance_s=10.0)

    def test_small_skew_clamped_to_event(self):
        entry_ts = DECISION_AT + timedelta(seconds=5)
        skewed = tick(entry_ts, captured=entry_ts - timedelta(seconds=3))
        self.write_db([self.row()])
        self.write_ticks([skewed, good_ticks()[1]])
        manifest = self.export(clock_skew_tolerance_s=10.0)
        with open(manifest["outputs"]["outcomes"]["path"]) as f:
            out = json.loads(f.read())
        # Availability never precedes the quote event.
        self.assertEqual(out["entry"]["available_at"], out["entry"]["event_at"])

    def test_ambiguous_tick_join(self):
        wrong = tick(DECISION_AT + timedelta(seconds=5), symbol="SPY261220C00700000")
        self.write_db([self.row()])
        self.write_ticks([wrong])  # file named for SYMBOL, row claims another
        with self.assertRaises(StructuralError):
            self.export()

    def test_missing_provenance(self):
        self.write_db([self.row()])
        self.write_ticks([tick(DECISION_AT + timedelta(seconds=5), provenance="")])
        with self.assertRaises(StructuralError):
            self.export()

    def test_invalid_params(self):
        self.write_db([self.row()])
        self.write_ticks(good_ticks())
        for kw in ({"latency_s": -1}, {"horizon_minutes": 0},
                   {"max_quote_age_s": float("nan")}):
            with self.assertRaises(ValueError):
                self.export(**kw)


class RejectionTests(ExportFixture):
    def assert_rejected(self, reason, **kw):
        manifest = self.export(**kw)
        self.assertEqual(manifest["counts"]["accepted"], 0)
        self.assertEqual(manifest["counts"]["rejected"], {reason: 1})

    def test_naive_decision_ts(self):
        self.write_db([self.row(as_of="2026-12-01T15:00:00")])
        self.write_ticks(good_ticks())
        self.assert_rejected("invalid_decision_ts")

    def test_unparseable_symbol(self):
        self.write_db([self.row(symbol="NOT_AN_OCC")])
        self.assert_rejected("unparseable_symbol")

    def test_underlying_mismatch(self):
        self.write_db([self.row(symbol="QQQ261220C00600000")])
        self.assert_rejected("underlying_mismatch")

    def test_session_mismatch(self):
        self.write_db([self.row(session="2026-12-02")])
        self.assert_rejected("session_mismatch")

    def test_no_tick_file(self):
        self.write_db([self.row()])
        self.assert_rejected("no_tick_file")

    def test_no_timely_entry_quote(self):
        self.write_db([self.row()])
        self.write_ticks([tick(DECISION_AT + timedelta(seconds=300))])
        self.assert_rejected("no_timely_entry_quote", max_entry_wait_s=180.0)

    def test_crossed_entry_quote(self):
        self.write_db([self.row()])
        ticks = good_ticks()
        ticks[0]["bid"], ticks[0]["ask"] = 1.2, 1.1
        self.write_ticks(ticks)
        self.assert_rejected("entry_quote_crossed_quote")

    def test_stale_entry_quote(self):
        self.write_db([self.row()])
        ticks = good_ticks()
        ticks[0]["quote_age_s"] = 999.0
        self.write_ticks(ticks)
        self.assert_rejected("entry_quote_stale_quote")

    def test_stale_exit_quote(self):
        self.write_db([self.row()])
        ticks = good_ticks()
        ticks[1]["quote_age_s"] = 999.0
        self.write_ticks(ticks)
        self.assert_rejected("exit_quote_stale_quote")

    def test_no_exit_quote(self):
        self.write_db([self.row()])
        self.write_ticks(good_ticks()[:1])
        self.assert_rejected("no_exit_quote")


if __name__ == "__main__":
    unittest.main()
