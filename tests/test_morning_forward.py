import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from oracle.ml import morning_exits as study
from oracle.ml.attribution import make_client_order_id
from oracle.ml.morning_evidence import link_order_export, primary
from research_capture import ResearchCapture, paper_scan
from research_ledger import ResearchLedger
from tests.test_morning_exits import DAYS, OPEN, SYMBOL, write_ticks


@pytest.mark.parametrize("status,filled", [("filled", 3), ("canceled", 1), ("canceled", 0),
                                           ("rejected", 0), ("timeout", 0)])
def test_persist_before_order_then_use_one_identity(tmp_path, monkeypatch, status, filled):
    from test_safety import TestEVEntryGate
    monkeypatch.chdir(tmp_path)
    trader = TestEVEntryGate()._trader()
    trader.use_ev_entry_gate = False
    trader.paper = True
    trader._risk_check = lambda *a, **k: {"allowed": True}
    trader.get_current_price = lambda *a: 600
    trader.rl_advisor = None
    trader.shadow_recorder = Mock()
    trader.shadow_recorder.on_decision.side_effect = lambda **kw: kw["decision_id"]
    trader.get_option_price = lambda _: {"bid": 1., "ask": 1.02, "ts": OPEN.isoformat()}
    ledger = ResearchLedger(str(tmp_path / "ledger.db"))
    trader.research_capture = ResearchCapture(ledger=ledger, enabled=True)
    observed = {}

    def post(url, **kwargs):
        (snap,) = ledger.snapshots(kind="candidate")
        did = snap["decision_id"]
        observed["id"] = did
        assert json.loads(snap["sizing_json"])["qty"] == 3
        assert json.loads(snap["extra_json"])["paper_scan_id"]
        assert json.loads(snap["prediction_json"])["exit_policy"]["stop_loss_pct"] == .30
        assert snap["quote_bid"] == 1. and snap["quote_ask"] == 1.02
        assert kwargs["json"]["client_order_id"] == make_client_order_id(did)
        if status == "timeout":
            raise TimeoutError()
        return SimpleNamespace(status_code=201, json=lambda: {"id": "o", "submitted_at": OPEN.isoformat()})

    def await_fill(oid, *, on_update):
        if filled:
            on_update({"status":"partially_filled","filled_qty":1,"filled_avg_price":1.01,
                       "updated_at":OPEN.isoformat()})
        assert any(e["event_type"] == "submitted" for e in ledger.events_for_order(oid))
        return {"id": oid, "status": status, "filled_qty": filled, "filled_avg_price": 1.01,
                "filled_at": OPEN.isoformat(), "canceled_at": OPEN.isoformat()}

    trader._await_fill = await_fill
    monkeypatch.setattr("smart_trader.requests.post", post)
    trader.save_active_trade = lambda trade: observed.update(trade=trade)
    with paper_scan(trader):
        trader.place_order_with_stops({"symbol": SYMBOL, "type": "call", "score": .9}, quantity=3)
    assert len(ledger.snapshots()) == 1 and "id" in observed
    events = ledger.get_decision(observed["id"])["events"]
    if status == "timeout":
        assert not any(e["event_type"] in ("fill", "reject", "cancel") for e in events)
    else:
        submitted = [e for e in events if e["event_type"] == "submitted"]
        assert len(submitted) == 1 and submitted[0]["qty"] == 3
        if status == "canceled":
            assert any(e["event_type"] == "cancel" for e in events)
        if filled:
            kind = "partial_fill" if filled < 3 else "fill"
            assert any(e["event_type"] == kind and e["qty"] == filled for e in events)
            assert observed["trade"]["decision_id"] == observed["id"]
    ledger.close()


def test_scheduler_records_real_windows_and_successful_exit_sweeps(tmp_path):
    from run_alpaca_intraday import IntradayScheduler
    from datetime import time
    ledger = ResearchLedger(str(tmp_path / "ledger.db"))
    capture = ResearchCapture(ledger=ledger, enabled=True)
    scheduler = object.__new__(IntradayScheduler)
    scheduler.cfg = SimpleNamespace(armed=True, max_hold_days=0, eod_close_enabled=False,
        eod_close_min=5, entry_start_et=time(9, 45), entry_cutoff_min=60, max_new_trades_per_day=3)
    scheduler.trader = Mock(paper=True, research_capture=capture)
    scheduler.trader.monitor_positions.side_effect = lambda: capture.on_scan_clock("position_check", "d")
    scheduler.shadow_runner = None
    scheduler.trades_today = 0
    for name in ("_roll_session", "reconcile_closed_from_fills", "_resolve_skip_counterfactuals",
                 "_resolve_shadow_counterfactuals", "_write_status", "_rank_and_enter"):
        setattr(scheduler, name, Mock())
    scheduler._pdt_ok = lambda: True
    for offset in (5, 17):
        at = OPEN + timedelta(minutes=offset)
        scheduler.trader.get_market_status.return_value = {"is_open": True, "timestamp": at.isoformat(),
            "next_close": (OPEN + timedelta(hours=6, minutes=30)).isoformat()}
        scheduler.scan_once()
    clock = list(ledger.conn.execute("SELECT kind,scan_id FROM paper_scan_clock"))
    assert sum(r["kind"] == "scan" for r in clock) == 2
    assert sum(r["kind"] == "position_check" for r in clock) == 2
    assert sum(r["kind"] == "exit_sweep" for r in clock) == 2
    assert sum(r["kind"] == "entry_window" for r in clock) == 1
    scheduler.trader.monitor_positions.side_effect = RuntimeError("down")
    scheduler.scan_once()
    assert ledger.conn.execute("SELECT count(*) FROM paper_scan_clock WHERE kind='exit_sweep'").fetchone()[0] == 2
    scheduler.trader.paper = False
    scheduler.scan_once()
    assert ledger.conn.execute("SELECT count(*) FROM paper_scan_clock WHERE kind='scan'").fetchone()[0] == 3
    ledger.close()


def test_observed_clock_and_ledger_run(tmp_path):
    db = tmp_path/"ledger.db"
    cal = tmp_path/"calendar.json"
    at = OPEN + timedelta(minutes=17)
    cal.write_text(json.dumps([{"date": DAYS[0], "open": "09:30", "close": "16:00", "capture_complete": True}]))
    ledger = ResearchLedger(str(db))
    ledger.record_snapshot(decision_id="d", accepted=True, symbol=SYMBOL, underlying="SPY",
        event_at=at.isoformat(), strategy_version="smart_trader", sizing={"qty": 1},
        prediction={"exit_policy": {"stop_loss_pct": .1, "take_profit_pct": .2, "trailing_stop_distance": .05}},
        extra={"capture_stage": "paper_pre_submit", "paper_scan_id": "s0",
               "client_order_id": make_client_order_id("d"), "gross_expected_value": 20})
    ledger.conn.execute("UPDATE snapshots SET received_at_utc=?", (at.isoformat(),))
    for scan, seconds in enumerate((0, 900, 1800, 2700, 3610)):
        start = at + timedelta(seconds=seconds-1)
        for kind, offset in (("scan", 0), ("exit_sweep", .1), ("entry_window", .5), ("finished", 2)):
            ledger.conn.execute("INSERT INTO paper_scan_clock VALUES (?,?,?,?)",
                (f"s{scan}", kind, "", (start + timedelta(seconds=offset)).isoformat()))
        if scan == 1:
            ledger.conn.execute("INSERT INTO paper_scan_clock VALUES (?,?,?,?)",
                ("s1", "position_check", "d", (at + timedelta(seconds=900)).isoformat()))
    ledger.conn.commit()
    ledger.close()
    def bid(sec):
        if sec == 10:  # spike between actual exit checks
            return 1.5
        if sec == 900:
            return 1.30
        if sec == 905:  # sell after the check crosses the *next* observed bid
            return 1.18
        return 1.0
    write_ticks(tmp_path, [(at + timedelta(seconds=s), bid(s), bid(s)+.02) for s in range(0, 3620, 5)])
    result = study.run(db, tmp_path, cal)
    fill = result["rows"][0]["entries"]["market"]
    assert fill["exits"]["current"]["exit_at"] == (at + timedelta(seconds=10)).astimezone(
        study._time(at.isoformat()).tzinfo).isoformat()
    assert fill["scan_exits"]["current"]["trigger_at"] == at + timedelta(seconds=900)
    assert study._time(fill["scan_exits"]["current"]["exit_at"]) == at + timedelta(seconds=905)
    assert fill["scan_exits"]["current"]["pnl_1x"] == pytest.approx(11.96)
    result_primary = result["primary_morning"]
    assert result_primary["status"] == "INSUFFICIENT_EVIDENCE"
    assert result_primary["evidence"] == {"forward_sessions": 1, "resolved_morning_opportunities": 1,
                                          "qualified_paper_fills": 0}
    assert result["daily_capture_health"][DAYS[0]]["complete_60m_quote_paths"] == 1
    assert result_primary["timing_comparison_on_identical_resolved_entries"]["count"] == 1
    assert result_primary["best_incremental_session"]["date"] == DAYS[0]

    # Recover an acknowledged purchase by exact client ID and audit two exit orders.
    ledger = ResearchLedger(str(db))
    capture = ResearchCapture(ledger=ledger, enabled=True)
    ledger.conn.execute("UPDATE snapshots SET sizing_json=?", (json.dumps({"qty": 3}),))
    capture.on_exit_order("d", "partial-sell", 1)
    capture.on_exit_order("d", "final-sell", 2)
    ledger.close()
    orders = tmp_path / "orders.csv"
    orders.write_text("id,client_order_id,side,symbol,status,qty,filled_qty\n"
                      f"buy,{make_client_order_id('d')},buy,{SYMBOL},filled,3,3\n")
    activity = tmp_path / "activity.csv"
    activity.write_text("id,activity_type,order_id,symbol,side,qty,price,net_amount\n" +
                        "".join(f"fill-{oid},FILL,{oid},{SYMBOL},{side},{qty},1.02,\n"
                                f"fee-{oid},FEE,{oid},,,,,-0.01\n" for oid, side, qty in
                                [("buy", "buy", 3), ("partial-sell", "sell", 1), ("final-sell", "sell", 2)]))
    exact = study.run(db, tmp_path, cal, paper_activities=activity, paper_orders=orders)
    assert exact["primary_morning"]["evidence"]["qualified_paper_fills"] == 1
    assert exact["broker_paper"]["after_fee_pnl"] == pytest.approx(-.03)


def test_late_order_status_matches_only_exact_identity():
    cid = make_client_order_id("d")
    row = {"decision_id":"d", "origin":"scheduler", "client_order_id":cid, "symbol": SYMBOL}
    order = {"client_order_id":cid, "id":"order1", "side":"buy", "symbol":SYMBOL, "status":"canceled",
             "filled_qty":"1", "qty":"2"}
    events = {}
    assert link_order_export([row], events, [dict(order, client_order_id="other"), order, order]) == 1
    assert len(events["d"]) == 1 and row["paper_order"]["status"] == "canceled"
    with pytest.raises(ValueError):
        link_order_export([row], events, [dict(order, symbol="OTHER")])


def test_primary_uses_distinct_paired_fills_and_session_evidence():
    first = date.fromisoformat(study.FIRST_FORWARD)
    days = [(first+timedelta(days=i)).isoformat() for i in range(90) if (first+timedelta(days=i)).weekday()<5][:60]
    rows, actual = [], []
    for index, day in enumerate(days):
        for j in range(4):
            did = f"{day}-{j}"
            gain = (10 + (index%3) * 2) if j else -2
            exits = {p: {"status":"closed", "pnl_1x":v, "pnl_1_5x":v-1}
                     for p,v in (("patient",gain),("current",gain-3-(index%2)))}
            rows.append({"decision_id":did, "day":day,"accepted":True,"origin":"scheduler","scan_matched":True,
                "status":"eligible","band":"morning","qty":1,"symbol":SYMBOL,
                "entries":{"market":{"status":"filled","scan_exits":exits,"exits":exits}}})
            actual.append({"decision_id":did,"symbol":SYMBOL,"entry_qty":1,"exit_qty":1,
                           "state":"fill_backed_after_order_fees"})
    def verdict(records, verified=True):
        health = {d:{"morning_entry_windows":1,"calendar_verified":verified,"incomplete_scans":0,
                     "morning_complete_pairs":0} for d in days}
        return primary(rows, days, health, {"decisions":records}, {}, 100000, study.FIRST_FORWARD)
    assert verdict(actual)["status"] == "ELIGIBLE_PENDING_HUMAN_REVIEW"
    assert verdict(actual[:99]+actual[:99])["status"] == "INSUFFICIENT_EVIDENCE"
    assert verdict(actual, False)["absolute_net_dollars"]["current"]["pnl_1_5x"] is None
    assert verdict(actual)["paired_dollars_per_session_ci95"]["ci_lo"] > 0
    assert verdict(actual)["best_incremental_session"]["delta_dollars"] == 16
    for r in rows:
        r["entries"]["market"]["scan_exits"]["patient"]["pnl_1_5x"] = -10
    assert verdict(actual)["status"] == "NO_VALIDATED_EDGE"


def test_real_position_monitor_records_an_unpriced_position(tmp_path, monkeypatch):
    from test_safety import TestEVEntryGate
    monkeypatch.chdir(tmp_path)
    trader = TestEVEntryGate()._trader()
    trader.paper = True
    ledger = ResearchLedger(str(tmp_path / "ledger.db"))
    trader.research_capture = ResearchCapture(ledger=ledger, enabled=True)
    trader.get_positions = lambda: [{"symbol": SYMBOL, "current_price": "0"}]
    (tmp_path / "active_trades.json").write_text(json.dumps(
        [{"decision_id": "d", "symbol": SYMBOL, "entry_price": 1.0}]))
    with paper_scan(trader):
        trader.monitor_positions()
    assert ledger.conn.execute("SELECT kind FROM paper_scan_clock WHERE decision_id='d'").fetchone()[0] == (
        "position_unavailable")
    ledger.close()
