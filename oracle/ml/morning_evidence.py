"""Recorded scheduler cadence, session coverage, and the primary morning comparison."""
from collections import Counter, defaultdict
from datetime import timedelta

from oracle.lab.purged_validation import paired_session_bootstrap
from oracle.ml.ingest import LedgerEvent
from oracle.ml.paired_execution import _time
from oracle.ml.promotion402 import evaluate_variant
from oracle.ml.replay import profit_factor, sharpe_ratio


def read_clock(conn, sessions):
    days = {day: {} for day in sessions}
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='paper_scan_clock'").fetchone():
        return days
    for rec in conn.execute("SELECT * FROM paper_scan_clock ORDER BY observed_at"):
        at = _time(rec["observed_at"])
        day = at.date().isoformat()  # US equity regular sessions are within one UTC date.
        if day not in sessions or not sessions[day][0] <= at <= sessions[day][1]:
            continue
        scan = days[day].setdefault(rec["scan_id"], {"positions": {}})
        if rec["kind"] in ("position_check", "position_unavailable"):
            scan["positions"][rec["decision_id"]] = (at, rec["kind"] == "position_check")
        else:
            scan[rec["kind"]] = at
    return days


def matches_scan(scan, at):
    if not all(key in scan for key in ("scan", "entry_window", "finished")):
        return False
    return scan["scan"] <= scan["entry_window"] <= at <= scan["finished"]


def checkpoints(scans, did):
    points = []
    for scan in scans.values():
        if did in scan["positions"]:
            points.append(scan["positions"][did])
        elif "exit_sweep" in scan:
            # A hypothetical runner can outlive the actual paper position.
            points.append((scan["exit_sweep"], True))
        elif "scan" in scan:
            points.append((scan["scan"], False))
    return sorted(points)


def link_order_export(rows, events, orders):
    """Recover late status and lost acknowledgements by exact client/broker ID only."""
    intents = {r["decision_id"]: r for r in rows if r["origin"] in ("scheduler", "manual")}
    clients = {r["client_order_id"]: d for d, r in intents.items() if r["client_order_id"]}
    owners = defaultdict(set)
    entry_ids = defaultdict(set)
    for did, records in events.items():
        for event in records:
            if event.broker_order_id:
                owners[event.broker_order_id].add(did)
                if event.event_type in ("submitted", "fill", "partial_fill"):
                    entry_ids[did].add(event.broker_order_id)
    matched = {}
    for order in orders:
        oid, client = order.get("id"), order.get("client_order_id")
        if not oid or order.get("side") != "buy":
            continue
        did = clients.get(client)
        if did is None and len(owners[oid]) == 1:
            did = next(iter(owners[oid]))
        if did not in intents:
            continue
        intent = intents[did]
        if ((owners[oid] and owners[oid] != {did}) or order.get("symbol") != intent["symbol"]
                or (entry_ids[did] and entry_ids[did] != {oid})
                or (client and client != intent["client_order_id"])):
            raise ValueError("inconsistent paper order identity")
        if did in matched and matched[did] != order:
            raise ValueError("conflicting paper order rows for one intent")
        if did in matched:
            continue
        if not owners[oid]:
            events.setdefault(did, []).append(LedgerEvent(event_type="submitted", broker_order_id=oid,
                                                        source="paper_order_export", decision_id=did))
            owners[oid].add(did)
        matched[did] = order
        intent["paper_order"] = {k: order.get(k) for k in
            ("id", "status", "qty", "filled_qty", "filled_avg_price", "filled_at", "canceled_at")}
    return len(matched)


def daily_health(rows, sessions, clocks):
    result = {}
    for day, (opening, _, verified) in sessions.items():
        scans = clocks[day].values()
        result[day] = {
            "calendar_verified": verified,
            "scans": len(clocks[day]),
            "armed_entry_windows": sum("entry_window" in s for s in scans),
            "morning_entry_windows": sum("entry_window" in s and opening <= s["entry_window"] <
                                         opening + timedelta(minutes=30) for s in scans),
            "incomplete_scans": sum(not {"scan", "finished", "exit_sweep"} <= s.keys() or
                                    "intent_capture_failed" in s for s in scans),
            "pre_submit_intents": 0, "linked_to_entry_scan": 0, "complete_60m_quote_paths": 0,
            "eligible_60m_intents": 0, "morning_complete_pairs": 0, "legacy_accepted": 0}
    for row in rows:
        h = result[row["day"]]
        if not row["accepted"]:
            continue
        if row["origin"] == "legacy":
            h["legacy_accepted"] += 1
        if row["origin"] != "scheduler":
            continue
        h["pre_submit_intents"] += 1
        h["linked_to_entry_scan"] += int(row["scan_matched"])
        if row["status"] != "outside_common_window":
            h["eligible_60m_intents"] += 1
            h["complete_60m_quote_paths"] += int(row.get("full_quote_path", False))
    return result


def primary(rows, sessions, health, truth, skipped, capital, first_forward):
    policies = ("current", "patient")
    costs = ("pnl_1x", "pnl_1_5x")
    days = {day: {p: {c: 0.0 for c in costs} for p in policies} for day in sessions}
    incomplete = {d for d, h in health.items() if not h["calendar_verified"] or
                  not h["morning_entry_windows"] or h["incomplete_scans"]}
    audited = {r["decision_id"]: r for r in truth.get("decisions", [])}
    states = Counter()
    patient_pnls, resolved, qualified = [], set(), set()
    timing_totals = {mode: {p: {c: 0.0 for c in costs} for p in policies}
                     for mode in ("tick", "scheduler")}
    timing_count = 0
    for row in rows:
        if not row["accepted"] or row["origin"] == "manual" or row["band"] != "morning":
            continue
        did, day = row["decision_id"], row["day"]
        if row["status"] == "outside_common_window":
            continue
        if not row["scan_matched"]:
            states["unverified_entry_scan"] += 1
            incomplete.add(day)
            continue
        fill = row["entries"].get("market", {})
        if did in skipped or fill.get("status") == "market_depth_miss":
            states[skipped.get(did, "market_depth_miss")] += 1
            if did not in skipped:
                resolved.add(did)
            continue
        exits = fill.get("scan_exits", {})
        if any(exits.get(p, {}).get("status") != "closed" for p in policies):
            states["unresolved_pair"] += 1
            incomplete.add(day)
            continue
        states["paired"] += 1
        resolved.add(did)
        health[day]["morning_complete_pairs"] += 1
        for p in policies:
            for c in costs:
                days[day][p][c] += exits[p][c]
        patient_pnls.append(exits["patient"]["pnl_1x"])
        a = audited.get(did, {})
        if (a.get("state") == "fill_backed_after_order_fees" and a.get("symbol") == row["symbol"]
                and a.get("entry_qty") == row["qty"] == a.get("exit_qty")):
            qualified.add(did)
        tick = fill["exits"]
        if all(tick[p]["status"] == "closed" for p in policies):
            timing_count += 1
            for mode, outcomes in (("tick", tick), ("scheduler", exits)):
                for p in policies:
                    for c in costs:
                        timing_totals[mode][p][c] += outcomes[p][c]

    complete = {d: v for d, v in days.items() if d not in incomplete}
    delta = {d: v["patient"]["pnl_1x"] - v["current"]["pnl_1x"] for d, v in complete.items()}
    bootstrap = paired_session_bootstrap(delta)
    stress_bootstrap = paired_session_bootstrap(
        {d: v["patient"]["pnl_1_5x"] - v["current"]["pnl_1_5x"] for d, v in complete.items()})
    best = max(delta, key=delta.get) if delta else None
    total = sum(delta.values())
    absolute = {p: {c: sum(day[p][c] for day in days.values()) if not incomplete else None
                    for c in costs} for p in policies}
    forward = bool(days) and min(days) >= first_forward
    evidence = {"forward_sessions": len(complete) if forward else 0,
                "resolved_morning_opportunities": len(resolved), "qualified_paper_fills": len(qualified)}
    metrics = {"status": "ok", "by_friction_mult": {
        "1.0": {"expectancy_per_trade": sum(patient_pnls)/len(patient_pnls) if patient_pnls else None,
                "profit_factor": profit_factor(patient_pnls),
                "sharpe_daily_ann": sharpe_ratio([v["patient"]["pnl_1x"]/capital for v in complete.values()]),
                "n_executed": len(qualified)},
        "1.5": {"net_pnl": absolute["patient"]["pnl_1_5x"]}}}
    gate = evaluate_variant({"variants": {"patient": metrics},
                             "paired_vs_baseline": {"patient": {"bootstrap": bootstrap}},
                             "session_calendar": {"n_sessions": evidence["forward_sessions"]},
                             "trade_universe": {"trades_kept": len(resolved)}}, "patient")
    if incomplete or not forward or any(c["pass"] is not True for c in gate["criteria"]
                                        if c["name"].startswith("E")):
        gate["verdict"] = "INSUFFICIENT_EVIDENCE"
        gate["why"] = "Incomplete capture, retrospective dates, or a forward evidence floor is unmet."
    return {"comparison": "baseline market entries, first 30 minutes, scheduler-timed patient minus current",
            "status": gate["verdict"], "gate": gate, "evidence": evidence, "counts": dict(states),
            "incomplete_sessions": sorted(incomplete), "absolute_net_dollars": absolute,
            "paired_dollars_per_session_ci95": bootstrap, "paired_dollars_per_session_ci95_1_5x": stress_bootstrap,
            "ci_scope": "complete sessions only",
            "daily": {d: None if d in incomplete else v for d, v in days.items()},
            "best_incremental_session": {"date": best, "delta_dollars": delta.get(best),
                "fraction_of_total_gain": delta[best]/total if best and total > 0 else None,
                "total_delta_without_best": total-delta[best] if best else None},
            "timing_comparison_on_identical_resolved_entries": {
                "count": timing_count, "absolute_net_dollars": timing_totals if timing_count else None,
                "incremental_net_dollars": {mode: {c: v["patient"][c] - v["current"][c] for c in costs}
                                            for mode, v in timing_totals.items()} if timing_count else None}}
