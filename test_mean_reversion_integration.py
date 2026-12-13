import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mean_reversion_integration import (RiskLimits, _features, accounting,
                                        causal_quote, load_ticks, main,
                                        promotion_gate, record_run,
                                        run_replay, select_contract,
                                        walk_forward)
from mean_reversion_ledger import Ledger
from mean_reversion_replay import Bar
from research_replay import ExecutionModel

B1, B2 = "2026-01-05T15:00:00+00:00", "2026-01-06T15:00:00+00:00"
B3, B4 = "2026-01-07T15:00:00+00:00", "2026-01-08T15:00:00+00:00"
# Williams entry signals on B2's completed bar (fill at B3's open), exit
# signals on B3 (close 102 > prior high 100; fill at B4).
BARS = [Bar(B1, 99, 100, 90, 99), Bar(B2, 99, 100, 90, 90),
        Bar(B3, 92, 103, 90, 102), Bar(B4, 101, 103, 99, 102)]

CALLA = "SPY260206C00100000"
CALLB = "SPY260206C00105000"
PUTX = "SPY260206P00100000"
T1 = "2026-01-07T14:59:30+00:00"


def tick(ts, bid, ask, bid_size=4, ask_size=2, age=1.0):
    return dict(ts=ts, bid=bid, ask=ask, bid_size=bid_size, ask_size=ask_size,
                quote_age_s=age, provenance="indicative_latest")


TICKS = {
    # One-sided tick is skipped; the 15:30 decoy is after the B3 decision and
    # must never be seen by it; the Jan-8 tick prices the exit.
    CALLA: [tick("2026-01-07T14:58:00+00:00", None, 2.2),
            tick(T1, 2.0, 2.1),
            tick("2026-01-07T15:30:00+00:00", 0.5, 0.55),
            tick("2026-01-08T14:59:30+00:00", 3.0, 3.1)],
    # Tighter spread but an hour stale at B3: freshness wins first.
    CALLB: [tick("2026-01-07T14:00:00+00:00", 2.0, 2.02)],
    # Fresher than CALLA but the wrong right for right="C".
    PUTX: [tick("2026-01-07T14:59:45+00:00", 2.0, 2.1)],
}
STALE_TICKS = {CALLA: TICKS[CALLA][:3]}  # no Jan-8 tick: exit goes stale


def report(ticks=TICKS, limits=None, bars=BARS, **kw):
    return run_replay(bars, "williams", ticks, ExecutionModel(),
                      limits or RiskLimits(), **kw)


def write_quotes(dirpath, ticks=TICKS):
    for symbol, rows in ticks.items():
        with open(Path(dirpath) / f"{symbol}.jsonl", "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(dict(row, symbol=symbol)) + "\n")


class SelectionTests(unittest.TestCase):
    def test_causal_quote_ignores_future_and_inexecutable_ticks(self):
        quote = causal_quote(TICKS[CALLA], B3)
        self.assertEqual((quote["bid"], quote["ask"]), (2.0, 2.1))
        self.assertEqual(quote["source_ts"], T1)
        self.assertAlmostEqual(quote["quote_age_s"], 31.0)  # 1s recorded + 30s
        self.assertIsNone(causal_quote(TICKS[CALLA], "2026-01-07T14:00:00+00:00"))

    def test_freshness_beats_spread_then_right_filter(self):
        symbol, quote = select_contract(TICKS, B3)
        self.assertEqual(symbol, CALLA)
        self.assertAlmostEqual(quote["quote_age_s"], 31.0)
        self.assertEqual(select_contract(TICKS, B3, right="P")[0], PUTX)
        self.assertEqual(select_contract({}, B3), (None, None))

    def test_load_ticks_round_trip_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            write_quotes(d)
            (Path(d) / "README.txt").write_text("ignored")
            loaded = load_ticks(d)
            self.assertEqual(sorted(loaded), [CALLA, CALLB, PUTX])
            self.assertEqual(loaded[CALLA][1]["bid"], 2.0)
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "NOTANOPTION.jsonl").write_text("{}\n")
            with self.assertRaises(ValueError):
                load_ticks(d)
        with tempfile.TemporaryDirectory() as d:
            with open(Path(d) / f"{CALLA}.jsonl", "w", encoding="utf-8") as fh:
                fh.write(json.dumps(dict(tick(T1, 2.0, 2.1), symbol=CALLB)) + "\n")
            with self.assertRaises(ValueError):
                load_ticks(d)


class RiskLimitTests(unittest.TestCase):
    def test_invalid_limits_rejected(self):
        for bad in (dict(max_budget_per_trade=-1),
                    dict(max_spread_pct=float("inf")),
                    dict(max_quote_age_s=0)):
            with self.assertRaises(ValueError):
                RiskLimits(**bad)

    def test_fail_closed_reasons(self):
        model, limits = ExecutionModel(), RiskLimits()
        self.assertEqual(limits.check(None, 1, model),
                         ["no_causal_executable_quote"])
        fresh = dict(bid=2.0, ask=2.1, bid_size=4, ask_size=2, quote_age_s=31.0)
        self.assertEqual(limits.check(fresh, 1, model), [])
        tight = RiskLimits(max_budget_per_trade=100)
        self.assertEqual(tight.check(fresh, 1, model),
                         ["budget_212.02_over_100"])
        wide = dict(fresh, bid=1.0, ask=1.4)
        self.assertEqual(limits.check(wide, 1, model),
                         ["spread_33.33pct_over_15.0"])
        old = dict(fresh, quote_age_s=61.0)
        self.assertEqual(limits.check(old, 1, model),
                         ["quote_age_61.0s_over_60.0"])


class ReplayTests(unittest.TestCase):
    def test_closed_trade_on_captured_quotes(self):
        rep = report()
        self.assertEqual(rep["evidence"], "recorded_option_quotes")
        self.assertEqual(rep["promotion"], "BLOCK")
        self.assertEqual((rep["quantity"], rep["scenario"]), (1, "base"))
        self.assertEqual(rep["selections"],
                         [dict(entry=B3, contract=CALLA, quote_ts=T1)])
        self.assertEqual(rep["blocked"], [])
        (row,) = rep["ledger"]
        self.assertEqual((row["status"], row["contract"]), ("closed", CALLA))
        self.assertAlmostEqual(row["purchase"]["price"], 2.12)
        self.assertAlmostEqual(row["purchase"]["cash"], -212.02)
        self.assertAlmostEqual(row["sale"]["price"], 2.98)
        self.assertAlmostEqual(row["sale"]["cash"], 297.98)
        self.assertAlmostEqual(row["net_usd"], 85.96)

    def test_budget_breach_blocks_fail_closed(self):
        rep = report(limits=RiskLimits(max_budget_per_trade=100))
        self.assertEqual(rep["selections"], [])
        (row,) = rep["ledger"]
        self.assertEqual(row["status"], "missing_selection")
        (miss,) = rep["blocked"]
        self.assertEqual(miss["contract"], CALLA)
        self.assertEqual(miss["reasons"], ["budget_212.02_over_100"])

    def test_stale_exit_left_unresolved(self):
        (row,) = report(ticks=STALE_TICKS)["ledger"]
        self.assertEqual(row["status"], "exit_unfilled")
        self.assertEqual(row["remaining_contracts"], 1)
        self.assertEqual(row["sale"]["liquidity"], "stale")
        self.assertIsNone(row["net_usd"])


class LedgerTests(unittest.TestCase):
    def record(self, rep, limits=None, path=None):
        limits = limits or RiskLimits()
        return record_run(Ledger(path), rep, ExecutionModel(), limits)

    def test_idempotent_cohorts(self):
        rep = report()
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            # decision + intent + entry fill + exit fill.
            self.assertEqual(self.record(rep, path=path), 4)
            self.assertEqual(self.record(rep, path=path), 0)
            # A different protocol is a different cohort, not a conflict.
            self.assertEqual(
                self.record(rep, RiskLimits(max_budget_per_trade=400.0),
                            path=path), 4)

    def test_conflicting_payload_raises(self):
        rep = report()
        tampered = copy.deepcopy(rep)
        tampered["ledger"][0]["purchase"]["price"] = 9.99
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            self.record(rep, path=path)
            with self.assertRaises(ValueError):
                self.record(tampered, path=path)

    def test_accounting_matches_replay_when_flat(self):
        rep = report()
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            self.record(rep, path=path)
            (book,) = accounting(path)
            self.assertEqual((book["strategy"], book["instrument"]),
                             ("williams", CALLA))
            self.assertEqual((book["position"], book["decisions"],
                              book["fills"], book["marks"], book["abstains"]),
                             (0, 1, 2, 0, 0))
            self.assertAlmostEqual(book["fees"], 0.04)
            self.assertAlmostEqual(book["realized"], rep["ledger"][0]["net_usd"])

    def test_open_position_is_marked_not_realized(self):
        rep = report(bars=BARS[:3])
        self.assertEqual(rep["ledger"][0]["status"], "open")
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            # decision + intent + entry fill + open mark.
            self.assertEqual(self.record(rep, path=path), 4)
            (book,) = accounting(path)
            self.assertEqual((book["position"], book["marks"]), (1, 1))
            self.assertIsNone(book["realized"])

    def test_blocked_and_stale_paths_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            blocked = report(limits=RiskLimits(max_budget_per_trade=100))
            self.assertEqual(self.record(
                blocked, RiskLimits(max_budget_per_trade=100), path=path), 1)
            (book,) = accounting(path)
            self.assertEqual((book["abstains"], book["position"]), (1, 0))
            self.assertEqual(book["realized"], 0.0)
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "ledger.db")
            # decision + intent + entry fill + exit-miss abstain.
            self.assertEqual(self.record(report(ticks=STALE_TICKS),
                                         path=path), 4)
            (book,) = accounting(path)
            self.assertEqual((book["position"], book["fills"],
                              book["abstains"]), (1, 1, 1))
            self.assertIsNone(book["realized"])


def synthetic_bars(n=30):
    start = datetime(2026, 2, 2, 15, tzinfo=timezone.utc)
    bars = []
    for i in range(n):
        o = 100 + (i % 7) * 0.5
        c = o + (0.4 if i % 3 == 0 else -0.3)
        bars.append(Bar((start + timedelta(days=i)).isoformat(), o,
                        max(o, c) + 0.2, min(o, c) - 0.2, c))
    return bars


class WalkForwardTests(unittest.TestCase):
    def test_fold_geometry_and_train_only_scaler(self):
        bars = synthetic_bars()
        wf = walk_forward(bars, "williams", folds=3, embargo=1)
        self.assertEqual(wf["labeled_bars"], len(bars) - 2)
        self.assertEqual(len(wf["folds"]), 3)
        self.assertEqual(wf["promotion"], "BLOCK")
        self.assertIn("lightgbm", " ".join(wf["reasons"]))
        previous_end = None
        for fold in wf["folds"]:
            self.assertEqual(fold["train"][0], 0)
            self.assertEqual(fold["train"][1] + fold["embargo"],
                             fold["test"][0])
            if previous_end is not None:
                self.assertEqual(fold["test"][0], previous_end)
            previous_end = fold["test"][1]
            train = range(fold["train"][1])
            features = [_features(bars, i) for i in train]
            for j, mean in enumerate(fold["scaler_mean"]):
                self.assertAlmostEqual(
                    mean, sum(f[j] for f in features) / len(features))
            for key in ("accuracy_model", "accuracy_rule",
                        "accuracy_majority"):
                self.assertGreaterEqual(fold[key], 0.0)
                self.assertLessEqual(fold[key], 1.0)
        self.assertEqual(previous_end, wf["labeled_bars"])

    def test_deterministic(self):
        bars = synthetic_bars()
        self.assertEqual(walk_forward(bars, "williams"),
                         walk_forward(bars, "williams"))

    def test_insufficient_data_rejected(self):
        with self.assertRaises(ValueError):
            walk_forward(BARS, "williams")
        with self.assertRaises(ValueError):
            walk_forward(synthetic_bars(), "williams", folds=1)


class GateTests(unittest.TestCase):
    def test_always_blocks_naming_missing_evidence(self):
        verdict = promotion_gate(report())
        self.assertEqual(verdict["promotion"], "BLOCK")
        text = " ".join(verdict["reasons"])
        self.assertIn("OPRA", text)
        self.assertIn("walk-forward", text)
        self.assertIn("lightgbm", text)
        self.assertIn("submission path", text)

    def test_supplied_validation_and_foreign_evidence(self):
        verdict = promotion_gate(report(), validation=dict(folds=[]))
        self.assertEqual(verdict["promotion"], "BLOCK")
        self.assertNotIn("walk-forward", " ".join(verdict["reasons"]))
        verdict = promotion_gate(dict(evidence="underlying_proxy"))
        self.assertIn("replay evidence is not recorded option quotes",
                      verdict["reasons"])


class CliTests(unittest.TestCase):
    def run_main(self, argv):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(main(argv), 0)
        return json.loads(buffer.getvalue())

    def test_replay_record_status_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            bars_path = str(Path(d) / "bars.json")
            with open(bars_path, "w", encoding="utf-8") as fh:
                json.dump([dict(timestamp=b.timestamp, open=b.open,
                                high=b.high, low=b.low, close=b.close)
                           for b in BARS], fh)
            quotes_dir = Path(d) / "quotes"
            quotes_dir.mkdir()
            write_quotes(quotes_dir)
            db = str(Path(d) / "ledger.db")
            argv = ["--bars", bars_path, "--quotes-dir", str(quotes_dir),
                    "--db", db]
            out = self.run_main(argv)
            self.assertEqual(out["report"]["ledger"][0]["status"], "closed")
            self.assertEqual(out["recorded_events"], 4)
            self.assertEqual(out["gate"]["promotion"], "BLOCK")
            self.assertAlmostEqual(out["books"][0]["realized"], 85.96)
            self.assertEqual(self.run_main(argv)["recorded_events"], 0)
            status = self.run_main(["--status", "--db", db])
            self.assertEqual(status["books"][0]["instrument"], CALLA)


if __name__ == "__main__":
    unittest.main()
