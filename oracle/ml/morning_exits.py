"""Offline matched experiment on Oracle's recorded long-option decisions."""
import argparse
import csv
import json
from collections import Counter
from contextlib import closing
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from exit_replay import QuoteTick
from oracle.ml import gbm
from oracle.ml.backtest402 import compute_oof_gbm
from oracle.ml.broker_truth import audit_activities
from oracle.ml.ingest import connect, load_events
from oracle.ml.morning_evidence import checkpoints, daily_health, link_order_export, matches_scan, primary, read_clock
from oracle.ml.morning_exit_paths import (HORIZON, MAX_GAP, TTL, Tape, entry, exit_pair, finite,
                                          full_quote_path, scan_exit_pair)
from oracle.ml.paired_execution import _time
from oracle.ml.replay import DEFAULT_HOLDOUT, gate_direction
from oracle.ml.schema import parse_utc
from oracle.ml.valuation import parse_occ_symbol

ET = ZoneInfo("America/New_York")
FIRST_FORWARD = "2026-12-08"
TIGHT_SPREAD = .05
STARTING_CASH = 100_000
SLOTS = 5
ARMS = ("current", "patient", "patient_morning", "patient_tight", "patient_morning_tight",
        "patient_afternoon")


def session_calendar(path):
    """Exchange date/open/close in Eastern time, including early closes."""
    sessions = {}
    for row in json.loads(path.read_text()):
        day = date.fromisoformat(row["date"])
        def boundary(field):
            return datetime.combine(day, time.fromisoformat(row[field]), ET)
        opening, close = boundary("open"), boundary("close")
        if day.isoformat() in sessions or close <= opening or day.weekday() >= 5:
            raise ValueError(f"invalid or duplicate calendar session {day}")
        if day.isoformat() not in DEFAULT_HOLDOUT:
            sessions[day.isoformat()] = (opening, close, row.get("capture_complete") is True)
    if sessions and min(sessions) < FIRST_FORWARD <= max(sessions):
        raise ValueError("evaluate retrospective and forward sessions in separate runs")
    return sessions


def gbm_predictions(dataset):
    if dataset is None or not dataset.is_file():
        return {}, {"status": "missing_dataset"}
    if not gbm.LGBM_AVAILABLE or gbm.LGBM_VERSION != gbm.LGBM_PINNED:
        return {}, {"status": "dependency_unavailable", "detail": gbm.LGBM_WHY}
    probs, report = compute_oof_gbm(str(dataset))
    with closing(connect(str(dataset))) as conn:
        keyed = {r["decision_id"]: (r["snapshot_id"], _time(r["available_at"]),
                                    r["symbol"], probs[r["decision_id"]])
                 for r in conn.execute("SELECT decision_id,snapshot_id,available_at,symbol FROM features")
                 if r["decision_id"] in probs}
    return keyed, report


def observations(conn, sessions, quotes_dir, predictions, clocks):
    @lru_cache(maxsize=12)
    def tape_for(symbol):
        return Tape.read(quotes_dir / (symbol + ".jsonl"), symbol)

    rows, seen = [], set()
    sql = """SELECT * FROM snapshots WHERE kind='candidate' AND strategy_version='smart_trader'
             ORDER BY received_at_utc, snapshot_id"""
    for snap in conn.execute(sql):
        did = snap["decision_id"]
        if did in seen:
            continue
        seen.add(did)
        at = max(_time(snap["event_at_utc"]), _time(snap["received_at_utc"])).astimezone(ET)
        day = at.date().isoformat()
        if day not in sessions:
            continue
        opening, close, _ = sessions[day]
        morning = opening <= at < opening + timedelta(minutes=30)
        band = "morning" if morning else "afternoon" if at.hour >= 12 else "midmorning"
        symbol = snap["symbol"]
        row = {"decision_id": did, "symbol": symbol, "time": at, "day": day, "band": band,
               "accepted": bool(snap["accepted"]), "gbm": "no_prediction", "tight": None,
               "entries": {}, "status": "eligible"}
        extra = json.loads(snap["extra_json"] or "{}")
        scan_id = extra.get("paper_scan_id")
        origin = "legacy"
        if extra.get("capture_stage") == "paper_pre_submit":
            origin = "scheduler" if scan_id else "manual"
        row.update(origin=origin, scan_id=scan_id, client_order_id=extra.get("client_order_id"), session_close=close,
                   scan_matched=origin == "scheduler" and matches_scan(clocks[day].get(scan_id, {}), at))
        rows.append(row)
        if not row["accepted"]:
            row["status"] = "baseline_skip"
            continue
        if at < opening or at + TTL + HORIZON + MAX_GAP > close:
            row["status"] = "outside_common_window"
            continue
        contract = parse_occ_symbol(symbol)
        if (not contract or contract["expiration"] < day or snap["multiplier"] != 100
                or Path(symbol).name != symbol):
            row["status"] = "unresolved_contract"
            continue
        pred = predictions.get(did)
        if pred and pred[0] == snap["snapshot_id"] and pred[1] <= at and pred[2] == symbol:
            row["gbm"] = gate_direction(contract["option_type"], *pred[3])
        tape = tape_for(symbol)
        prior = tape.preceding(at)
        observed = parse_utc(snap["quote_ts_utc"])
        if prior is None and origin != "legacy" and observed:
            age = (at - observed).total_seconds()
            bid, ask = finite(snap["quote_bid"]), finite(snap["quote_ask"])
            if 0 <= age <= MAX_GAP.total_seconds() and bid and ask and 0 < bid <= ask:
                prior = QuoteTick(at.isoformat(), bid, ask, quote_age_s=age, provenance="decision_snapshot")
        if prior is None:
            row["status"] = "unresolved_decision_quote"
            continue
        if origin == "scheduler":
            row["full_quote_path"] = full_quote_path(tape, at, at + HORIZON)
        spread = (prior.ask - prior.bid) / ((prior.ask + prior.bid) / 2)
        row.update(spread_fraction=spread, tight=spread <= TIGHT_SPREAD + 1e-12)
        sizing = json.loads(snap["sizing_json"] or "{}")
        qty = finite(sizing.get("qty"))
        frozen = json.loads(snap["prediction_json"] or "{}").get("exit_policy") or {}
        levels = {dst: finite(frozen.get(src)) for src, dst in
                  (("stop_loss_pct", "stop_loss_percent"), ("take_profit_pct", "take_profit_percent"),
                   ("trailing_stop_distance", "trailing_stop_distance"))}
        # smart_trader freezes fractions; exit_manager takes percentage points
        # for stop/target and a fraction for its trailing distance.
        for field in ("stop_loss_percent", "take_profit_percent"):
            if levels[field] is not None:
                levels[field] *= 100
        if qty is None or qty < 1 or not qty.is_integer():
            row["status"] = "unresolved_size"
            continue
        row["qty"] = int(qty)
        checks = checkpoints(clocks[day], did) if row["scan_matched"] else []
        arm_profit = finite(extra.get("trailing_arm_profit")) or 0.0
        gross = finite(extra.get("gross_expected_value"))
        if gross is None and finite(snap["ev"]) is not None and finite(extra.get("round_trip_costs")) is not None:
            gross = snap["ev"] + float(extra["round_trip_costs"])
        for style in ("market", "limit"):
            fill = entry(tape, at, int(qty), style, gross, prior)
            row["entries"][style] = fill
            if fill["status"] == "filled":
                if (any(v is None or v <= 0 for v in levels.values())
                        or levels["trailing_stop_distance"] >= 1 or levels["stop_loss_percent"] > 100):
                    fill["exits"] = {k: {"status": "unresolved_exit_levels"} for k in ("current", "patient")}
                else:
                    fill["exits"] = exit_pair(tape, fill, int(qty), levels, arm_profit)
                    if row["scan_matched"]:
                        fill["scan_exits"] = scan_exit_pair(tape, fill, int(qty), levels, checks, close, arm_profit)
                        deadline = fill["at"] + HORIZON
                        first_check = next((t for t, ok in checks if ok and t >= deadline), close)
                        fill["scan_reserve_until"] = min(close, first_check + MAX_GAP + timedelta(seconds=1))
    return rows


def admission(rows, selector, style, *, scan_timed=False):
    """Freeze risk capacity across exit/filter arms, without reinvesting winners."""
    fills = []
    for row in rows:
        fill = row["entries"].get(style, {})
        if scan_timed and not row["scan_matched"]:
            continue
        if fill.get("status") == "filled" and (selector == "baseline" or row["gbm"] == "pass"):
            fills.append((fill["at"], row["decision_id"], fill))
    active, skipped = [], {}
    for at, did, fill in sorted(fills):
        active = [(until, cost) for until, cost in active if until >= at]
        if len(active) >= SLOTS:
            skipped[did] = "slots"
        elif sum(cost for _, cost in active) + fill["cost"] > STARTING_CASH:
            skipped[did] = "cash"
        else:
            until = at + HORIZON + MAX_GAP
            if scan_timed:
                until = fill["scan_reserve_until"] if "scan_reserve_until" in fill else row["session_close"]
            active.append((until, fill["cost"]))
    return skipped


def summarize(rows, sessions, selector, style, arm, skipped, uncertain_capacity):
    states = Counter()
    daily = {d: [0.0, 0.0] for d in sessions}
    incomplete = {d for d, (_, _, verified) in sessions.items() if not verified}
    incomplete.update(uncertain_capacity)
    pnls = []
    for row in rows:
        state = row["status"]
        if state not in ("baseline_skip", "outside_common_window"):
            if selector == "gbm" and row["gbm"] != "pass":
                state = row["gbm"]
            elif "morning" in arm and row["band"] != "morning":
                state = "time_filter"
            elif "afternoon" in arm and row["band"] != "afternoon":
                state = "time_filter"
            elif "tight" in arm and row["tight"] is False:
                state = "spread_filter"
            elif row["decision_id"] in skipped:
                state = skipped[row["decision_id"]]
            elif state == "eligible":
                fill = row["entries"][style]
                state = fill["status"]
                if state == "filled":
                    outcome = fill["exits"]["current" if arm == "current" else "patient"]
                    state = outcome["status"]
                    if state == "closed":
                        pnl = [outcome["pnl_1x"], outcome["pnl_1_5x"]]
                        pnls.append(pnl)
                        for i in range(2):
                            daily[row["day"]][i] += pnl[i]
        if state.startswith("unresolved"):
            incomplete.add(row["day"])
        states[state] += 1
    costs = {}
    for i, name in enumerate(("1.0x", "1.5x")):
        total = round(sum(p[i] for p in pnls), 6)
        costs[name] = {"net_dollars": None if incomplete else total,
                       "dollars_per_session": None if incomplete or not daily else total / len(daily),
                       "resolved_dollars_per_fill": total / len(pnls) if pnls else None,
                       "per_session": {d: None if d in incomplete else round(p[i], 6)
                                       for d, p in daily.items()}}
    return {"counts": dict(states), "incomplete_sessions": sorted(incomplete), "costs": costs}


def run(ledger, quotes_dir, calendar, dataset=None, paper_activities=None, paper_orders=None):
    missing = [k for k, ok in (("ledger", ledger.is_file()), ("quote_directory", quotes_dir.is_dir()),
                               ("calendar", calendar.is_file())) if not ok]
    if missing:
        return {"status": "INSUFFICIENT_DATA", "missing": missing,
                "primary_morning": {"status": "INSUFFICIENT_EVIDENCE"}, "daily_capture_health": {}}
    sessions = session_calendar(calendar)
    if not sessions:
        return {"status": "INSUFFICIENT_DATA", "missing": ["sessions"],
                "primary_morning": {"status": "INSUFFICIENT_EVIDENCE"}, "daily_capture_health": {}}
    predictions, model_info = gbm_predictions(dataset)
    with closing(connect(str(ledger))) as conn:
        clocks = read_clock(conn, sessions)
        rows = observations(conn, sessions, quotes_dir, predictions, clocks)
        truth = {"status": "not_supplied"}
        if paper_activities or paper_orders or any(r["origin"] != "legacy" for r in rows):
            events, _ = load_events(conn)
            for row in rows:
                if row["origin"] != "legacy":
                    row["paper_lifecycle"] = [
                        {"event": e.event_type, "broker_order_id": e.broker_order_id, "status": e.status,
                         "qty": e.qty, "price": e.price, "at": e.event_at}
                        for e in events.get(row["decision_id"], [])]
        if paper_orders:
            with paper_orders.open() as fh:
                link_order_export(rows, events, csv.DictReader(fh))
        if paper_activities:
            with paper_activities.open() as fh:
                audit = audit_activities(events, csv.DictReader(fh))
            ids = {row["decision_id"] for row in rows}
            actual = [d for d in audit["decisions"] if d["decision_id"] in ids]
            backed = [d for d in actual if d["state"] == "fill_backed_after_order_fees"]
            truth = {"status": "paper_activity_audit", "counts": dict(Counter(d["state"] for d in actual)),
                     "decisions": actual,
                     "without_events": len(ids) - len(actual), "after_fee_pnl": sum(
                         d["pnl_after_order_fees"] for d in backed) if backed else None,
                     "account_fees_fully_allocated": audit["account_fee_reconciliation_complete"]}
    matched_predictions = any(r["gbm"] in ("pass", "gated_out", "abstain") for r in rows)
    report = {}
    for selector in ("baseline", "gbm"):
        if selector == "gbm" and not matched_predictions:
            continue
        report[selector] = {}
        for style in ("market", "limit"):
            skipped = admission(rows, selector, style)
            # A missing entry might have used a slot even in the shared book
            # before a filter is applied. Its capacity effect cannot be priced.
            uncertain_capacity = {r["day"] for r in rows if (selector == "baseline" or r["gbm"] == "pass")
                                  and (r["status"].startswith("unresolved") or
                                       r["entries"].get(style, {}).get("status", "").startswith("unresolved"))}
            arms = {arm: summarize(rows, sessions, selector, style, arm, skipped, uncertain_capacity)
                    for arm in ARMS}
            report[selector][style] = arms
    matched = {}
    for selector, entries in report.items():
        for style, arms in entries.items():
            # Each comparison changes exactly one exit or selection rule.
            for left, right in (("current", "patient"), ("patient", "patient_morning"),
                                ("patient", "patient_tight"), ("patient_morning", "patient_morning_tight"),
                                ("patient_afternoon", "patient_morning")):
                for cost in ("1.0x", "1.5x"):
                    base = arms[left]["costs"][cost]["dollars_per_session"]
                    alt = arms[right]["costs"][cost]["dollars_per_session"]
                    key = f"{selector}/{style}/{right}-vs-{left}/{cost}"
                    matched[key] = alt - base if alt is not None and base is not None else None
    if not matched_predictions:
        report["gbm"] = {"status": "NO_MATCHED_PREDICTIONS", "counts": dict(Counter(
            r["gbm"] for r in rows if r["accepted"]))}
    closed = report["baseline"]["market"]["current"]["counts"].get("closed", 0)
    status = "DESCRIPTIVE_REPLAY" if closed else "INSUFFICIENT_DATA"
    health = daily_health(rows, sessions, clocks)
    comparison = primary(rows, sessions, health, truth, admission(rows, "baseline", "market", scan_timed=True),
                         STARTING_CASH, FIRST_FORWARD)
    if comparison["counts"].get("paired"):
        status = "DESCRIPTIVE_REPLAY"
    return {"status": status, "daily_capture_health": health, "primary_morning": comparison,
            "protocol": {"horizon_minutes": HORIZON.total_seconds() / 60,
            "tight_spread_fraction": TIGHT_SPREAD, "slots": SLOTS, "capital_dollars": STARTING_CASH,
            "first_forward_session": FIRST_FORWARD}, "period": "forward" if min(sessions) >= FIRST_FORWARD else "retrospective",
            "sessions": sorted(sessions), "decisions": len(rows), "gbm_model": model_info,
            "modeled": report, "paired_dollars_per_session": matched, "broker_paper": truth,
            "promotion": "RESEARCH_ONLY", "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "quotes-dir", "calendar", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--dataset", type=Path, help="optional matching walk-forward GBM store")
    ap.add_argument("--paper-orders", type=Path, help="optional orders_all.csv from the same paper account")
    ap.add_argument("--paper-activities", type=Path)
    args = ap.parse_args(argv)
    result = run(args.ledger, args.quotes_dir, args.calendar, args.dataset, args.paper_activities, args.paper_orders)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=args.out.parent, delete=False) as fh:
        json.dump(result, fh, indent=2, sort_keys=True, allow_nan=False, default=lambda dt: dt.isoformat())
    Path(fh.name).replace(args.out)
    summary = {k: result[k] for k in ("status", "decisions", "missing", "period", "daily_capture_health") if k in result}
    summary["primary_verdict"] = result.get("primary_morning", {}).get("status", "INSUFFICIENT_EVIDENCE")
    print(json.dumps(summary))
    return 2 if result["status"] == "INSUFFICIENT_DATA" else 0


if __name__ == "__main__":
    raise SystemExit(main())
