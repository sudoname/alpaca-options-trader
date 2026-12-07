import json
from datetime import datetime, timedelta

import pytest

from oracle.ml import morning_exits as study
from oracle.ml.morning_exit_paths import Tape, entry
from research_ledger import ResearchLedger


SYMBOL = "SPY261218C00600000"
DAYS = ["2026-12-08", "2026-12-09"]
OPEN = datetime.fromisoformat("2026-12-08T09:30:00-05:00")


def write_ticks(directory, observations):
    with (directory / (SYMBOL + ".jsonl")).open("w") as fh:
        for at, bid, ask in observations:
            fh.write(json.dumps({"ts": at.isoformat(), "bid": bid, "ask": ask, "bid_size": 20,
                                 "ask_size": 20, "provenance": "indicative_latest",
                                 "quote_age_s": 0}) + "\n")


def snapshot(db, did, at, accepted=True, strategy="smart_trader"):
    ledger = ResearchLedger(str(db))
    try:
        ledger.record_snapshot(
            decision_id=did, snapshot_id=did + "-snapshot", event_at=at.isoformat(),
            accepted=accepted, symbol=SYMBOL, underlying="SPY", strategy_version=strategy,
            sizing={"qty": 1}, extra={"gross_expected_value": 10},
            prediction={"exit_policy": {"stop_loss_pct": .10, "take_profit_pct": .20,
                                        "trailing_stop_distance": .05}})
        # Historical fixture: reproduce what the live ledger stamps at receipt.
        ledger.conn.execute("UPDATE snapshots SET received_at_utc=? WHERE decision_id=?",
                            (at.isoformat(), did))
        ledger.conn.commit()
    finally:
        ledger.close()


@pytest.fixture
def inputs(tmp_path):
    cal = tmp_path / "calendar.json"
    cal.write_text(json.dumps([{"date": d, "open": "09:30", "close": "16:00",
                                "capture_complete": True} for d in DAYS]))
    return (tmp_path / "ledger.db", tmp_path, cal, tmp_path / "dataset.sqlite")


def run_one(inputs, ticks, at=OPEN, **kw):
    db, root, _, _ = inputs
    snapshot(db, "d", at)
    write_ticks(root, [(at + timedelta(seconds=s), b, a) for s, b, a in ticks])
    return study.run(*inputs, **kw)


def test_fixed_entries_native_units_friction_and_zero_day(inputs, monkeypatch):
    monkeypatch.setattr(study, "gbm_predictions", lambda _: (
        {"d": ("d-snapshot", OPEN, SYMBOL, (0., 0., 1.))}, {"status": "ok"}))
    snapshot(inputs[0], "reject", OPEN, accepted=False)
    snapshot(inputs[0], "shadow", OPEN, strategy="kernel_shadow")
    at = OPEN + timedelta(hours=3)
    snapshot(inputs[0], "afternoon", at)
    morning = [(0, 1.00, 1.02), (1, 1.00, 1.02), (2, 1.10, 1.12),
               (3, 1.30, 1.32), (4, 1.50, 1.52), (5, 1.40, 1.42)]
    snapshot(inputs[0], "d", OPEN)
    # Identical paths in each time band. Afternoon is deliberately wide at decision.
    write_ticks(inputs[1], [(OPEN + timedelta(seconds=s), b, a) for s, b, a in morning] +
                [(at + timedelta(seconds=s), b, 1.20 if s == 0 else a) for s, b, a in morning])
    result = study.run(*inputs)
    rows = {r["decision_id"]: r for r in result["rows"]}
    assert set(rows) == {"reject", "d", "afternoon"}
    fill = rows["d"]["entries"]["market"]
    assert fill["price"] == pytest.approx(1.04)
    assert fill["exits"]["current"]["reason"] == "take_profit"
    assert fill["exits"]["current"]["pnl_1x"] == pytest.approx(23.96)
    assert fill["exits"]["patient"]["pnl_1x"] == pytest.approx(33.96)
    assert fill["exits"]["patient"]["pnl_1_5x"] == pytest.approx(30.94)
    assert fill["exits"]["patient"]["stop_overshoot_dollars"] == pytest.approx(4.5)
    assert result["modeled"]["baseline"]["market"]["patient_morning"]["costs"]["1.0x"][
        "dollars_per_session"] == pytest.approx(16.98)
    assert result["modeled"]["baseline"]["market"]["patient_tight"]["counts"]["spread_filter"] == 1
    assert result["modeled"]["gbm"]["market"]["current"]["counts"] == {
        "baseline_skip": 1, "closed": 1, "no_prediction": 1}
    assert result["paired_dollars_per_session"]["baseline/market/patient-vs-current/1.0x"] == 10
    assert result["broker_paper"] == {"status": "not_supplied"}


@pytest.mark.parametrize("gap,expected", [(29, "unresolved_entry_coverage"), (5, "limit_missed")])
def test_limit_misses_require_continuous_observations(inputs, gap, expected):
    at = OPEN
    times = [0, 1, 30, 31] if gap == 29 else [0, 1, 6, 11, 16, 21, 26, 31]
    write_ticks(inputs[1], [(at + timedelta(seconds=s), 1., 1.02) for s in times])
    tape = Tape.read(inputs[1] / (SYMBOL + ".jsonl"), SYMBOL)
    assert entry(tape, at, 1, "limit", 0., tape.preceding(at))["status"] == expected


def test_equal_horizons_missing_tail_and_early_close(inputs):
    inputs[2].write_text(json.dumps([{"date": DAYS[0], "open": "09:30", "close": "13:00",
                                      "capture_complete": True}]))
    snapshot(inputs[0], "late", OPEN + timedelta(hours=2, minutes=31))
    result = run_one(inputs, [(0, 1, 1.02), (1, 1, 1.02), (2, 1.3, 1.32), (3601, 4, 4.02)])
    arms = result["modeled"]["baseline"]["market"]
    assert arms["patient"]["counts"] == {"unresolved_exit": 1, "outside_common_window": 1}
    assert arms["patient"]["costs"]["1.0x"]["dollars_per_session"] is None
    assert arms["current"]["counts"]["closed"] == 1
    assert result["modeled"]["gbm"]["status"] == "NO_MATCHED_PREDICTIONS"


def test_full_horizon_and_unverified_session(inputs):
    cal = json.loads(inputs[2].read_text())
    cal[1]["capture_complete"] = False
    inputs[2].write_text(json.dumps(cal))
    result = run_one(inputs, [(0, 1, 1.02)] + [(s, 1, 1.02) for s in range(1, 3602, 5)])
    arms = result["modeled"]["baseline"]["market"]
    assert arms["patient"]["costs"]["1.0x"]["dollars_per_session"] is None
    assert arms["patient"]["costs"]["1.0x"]["per_session"] == {DAYS[0]: -6.04, DAYS[1]: None}
    assert result["rows"][0]["entries"]["market"]["exits"]["patient"]["reason"] == "forced_time_exit"


def test_unavailable_sources_and_snapshot_mismatch(inputs, monkeypatch):
    monkeypatch.setattr(study, "gbm_predictions", lambda _: (
        {"d": ("later-snapshot", OPEN, SYMBOL, (0., 0., 1.))}, {"status": "ok"}))
    result = run_one(inputs, [(0, 1., 1.02), (1, 1., 1.02), (2, .7, .72)])
    assert result["modeled"]["gbm"]["status"] == "NO_MATCHED_PREDICTIONS"
    file = inputs[1] / (SYMBOL + ".jsonl")
    file.write_text(file.read_text().replace("indicative_latest", "synthetic"))
    assert study.run(*inputs)["status"] == "INSUFFICIENT_DATA"
    file.unlink()
    assert study.run(*inputs)["modeled"]["baseline"]["market"]["current"]["counts"] == {
        "unresolved_decision_quote": 1}


def test_frozen_slots_and_budget():
    def row(i, cost):
        return {"decision_id": str(i), "gbm": "pass", "entries": {
            "market": {"status": "filled", "at": OPEN, "cost": cost}}}
    rows = [row(i, 100) for i in range(6)]
    assert study.admission(rows, "baseline", "market") == {"5": "slots"}
    assert study.admission([row(0, 99_950), row(1, 100)], "gbm", "market") == {"1": "cash"}


def test_input_preflight_and_no_broker_activity(inputs):
    assert study.run(*inputs)["missing"] == ["ledger"]
    paper = inputs[1] / "activities.csv"
    paper.write_text("id,activity_type\n")
    result = run_one(inputs, [(0, 1, 1.02), (1, 1, 1.02), (2, .5, .52)], paper_activities=paper)
    assert result["broker_paper"]["without_events"] == 1
    assert result["broker_paper"]["after_fee_pnl"] is None


def test_only_received_observations_can_price_entries(inputs):
    path = inputs[1] / (SYMBOL + ".jsonl")
    exchange = OPEN.isoformat()
    receipt = (OPEN + timedelta(seconds=4)).isoformat()
    row = {"ts": exchange, "captured_at_utc": receipt, "quote_ts_utc": exchange,
           "bid": 1., "ask": 1.02, "ask_size": 2, "bid_size": 2, "provenance": "indicative_latest"}
    path.write_text(json.dumps(row))
    tape = Tape.read(path, SYMBOL)
    assert tape.preceding(OPEN) is None
    assert tape.preceding(OPEN + timedelta(seconds=4)).quote_age_s == 4
    assert tape.preceding(OPEN + timedelta(seconds=11)) is None


@pytest.mark.skipif(not study.gbm.LGBM_AVAILABLE or study.gbm.LGBM_VERSION != study.gbm.LGBM_PINNED,
                    reason="requires pinned research LightGBM")
def test_native_walk_forward_store_returns_exact_snapshot_keys(tmp_path):
    from tests.test_oracle4_replay import _write_fixture
    store = tmp_path / "dataset.sqlite"
    _write_fixture(str(store))
    predictions, info = study.gbm_predictions(store)
    assert info["status"] == "ok" and predictions
    for did, (snapshot_id, at, symbol, probabilities) in predictions.items():
        assert snapshot_id == "s-" + did
        assert symbol and at.tzinfo and sum(probabilities) == pytest.approx(1)


def test_cli_persists_strict_json(inputs):
    run_one(inputs, [(0, 1, 1.02), (1, 1, 1.02), (2, .60, .62)])
    db, quotes, calendar, ds = inputs
    out = quotes / "report.json"
    assert study.main(["--ledger", str(db), "--quotes-dir", str(quotes), "--calendar", str(calendar),
                       "--dataset", str(ds), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["rows"][0]["time"] == OPEN.isoformat()
    assert report["modeled"]["baseline"]["market"]["patient"]["costs"]["1.0x"]["net_dollars"] < 0
    assert report["promotion"] == "RESEARCH_ONLY"
