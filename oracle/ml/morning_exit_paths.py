"""Executable quote paths shared by the frozen exit and the uncapped exit."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from datetime import timedelta
import json
import math

from cost_model import CONTRACT_MULTIPLIER, CostModel
from exit_replay import QuoteTick, replay_exit_path
from oracle.execution.limit_policy import compute_entry_limit
from oracle.ml.paired_execution import _time
from research_replay import ExecutionModel, simulate_fill

HORIZON = timedelta(minutes=60)
TTL = timedelta(seconds=30)
MAX_GAP = timedelta(seconds=10)
MODEL = ExecutionModel(max_quote_age_s=10, allow_partial=False)
SOURCES = {"indicative_latest", "indicative", "historical", "paper", "actual"}


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


@dataclass
class Tape:
    times: list
    ticks: list

    @classmethod
    def read(cls, path, symbol):
        observations = {}
        if path.exists():
            with path.open() as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("symbol", symbol) != symbol:
                        raise ValueError(f"mixed contracts in {path.name}")
                    # In older poller files ts is the exchange timestamp. The
                    # market data was first available at captured_at_utc.
                    stamp = _time(rec.get("captured_at_utc") or rec["ts"])
                    bid, ask, bs, az, age = (finite(rec.get(k)) for k in
                                             ("bid", "ask", "bid_size", "ask_size", "quote_age_s"))
                    if rec.get("quote_ts_utc"):
                        exchange_age = (stamp - _time(rec["quote_ts_utc"])).total_seconds()
                        if exchange_age < 0:
                            raise ValueError(f"future exchange timestamp in {path.name}")
                        age = max(exchange_age, age or 0)
                    src = rec.get("provenance")
                    if (src not in SOURCES or None in (bid, ask, bs, az, age)
                            or not 0 < bid <= ask or min(bs, az, age) < 0
                            or age > MODEL.max_quote_age_s):
                        tick = None
                    else:
                        tick = QuoteTick(stamp.isoformat(), bid, ask, bs, az, age, src)
                    if stamp in observations and tick != observations[stamp]:
                        raise ValueError(f"conflicting observations in {path.name} at {stamp}")
                    observations[stamp] = tick
        times = sorted(observations)
        return cls(times, [observations[t] for t in times])

    def preceding(self, at):
        i = bisect_right(self.times, at) - 1
        if i < 0 or self.ticks[i] is None:
            return None
        age = (at - self.times[i]).total_seconds() + self.ticks[i].quote_age_s
        return self.ticks[i] if age <= MODEL.max_quote_age_s else None


def entry(tape, at, qty, style, gross_ev, prior):
    arrival = at + timedelta(milliseconds=MODEL.latency_ms)
    deadline = at + TTL
    i = bisect_left(tape.times, arrival)
    if style == "limit":
        cap = compute_entry_limit(gross_ev=gross_ev, qty=qty, bid=prior.bid, ask=prior.ask,
                                  cost_model=CostModel(MODEL.cost), expiry_s=TTL.total_seconds())
        if not cap.is_ok:
            return {"status": "unresolved_ev"} if gross_ev is None else {"status": "limit_blocked"}
    last = arrival
    for k in range(i, len(tape.times)):
        ts, tick = tape.times[k], tape.ticks[k]
        if ts - last > MAX_GAP or tick is None:
            break
        if style == "limit" and ts > deadline:
            return {"status": "limit_missed"}
        fill = simulate_fill("buy", tick.quote(), qty, MODEL)
        if fill["status"] == "filled":
            if style == "market" or tick.ask <= cap.limit_price:
                if style == "limit":
                    # Conservative cap-touch simulation. Never pay through the limit.
                    fill["price"] = min(fill["price"], cap.limit_price)
                    fill["cash"] = -(fill["price"] * qty * CONTRACT_MULTIPLIER + fill["fees"])
                return {"status": "filled", "at": ts, "cost": -fill["cash"],
                        "price": fill["price"], "fees": fill["fees"], "index": k,
                        "mid": (tick.bid + tick.ask) / 2, "provenance": tick.provenance}
        if style == "market":
            return {"status": "market_depth_miss"}
        if ts == deadline:
            return {"status": "limit_missed"}
        last = ts
    return {"status": "unresolved_entry_coverage"}


def exit_pair(tape, fill, qty, levels, arm_profit=0):
    deadline = fill["at"] + HORIZON
    last = fill["at"]
    path = []
    complete = False
    for i in range(fill["index"] + 1, len(tape.times)):
        ts, tick = tape.times[i], tape.ticks[i]
        if ts - last > MAX_GAP or tick is None:
            break
        path.append(tick)
        if ts >= deadline:
            complete = True
            break
        last = ts
    results = {}
    for policy in ("current", "patient"):
        # roll_enabled only suppresses fixed take-profit inside evaluate_exit;
        # replay_exit_path cannot roll or submit an order.
        result = replay_exit_path({"entry_price": fill["price"]}, levels, path,
                                  model=MODEL, qty=qty, trigger_source="bid",
                                  roll_enabled=policy == "patient", force_exit_at_end=complete,
                                  arm_profit_pct=arm_profit)
        if result["status"] != "exited":
            results[policy] = {"status": "unresolved_exit"}
            continue
        results[policy] = economics(fill, qty, result, path)
    return results


def economics(fill, qty, result, path):
    pnl = result["proceeds"] - fill["cost"]
    # Fixed-fill friction sensitivity. Double-counting the observed spread
    # would wrongly penalize a quote replay that already crosses both sides.
    entry_friction = (fill["price"] - fill["mid"]) * qty * CONTRACT_MULTIPLIER + fill["fees"]
    exit_friction = 0
    for leg in result["fills"]:
        tick = path[leg["index"]]
        mid = (tick.bid + tick.ask) / 2
        exit_friction += (mid - leg["price"]) * leg["qty"] * CONTRACT_MULTIPLIER + leg["fees"]
    trigger = result["trigger"]
    overshoot = None
    if trigger["action"] in ("stop_loss", "trailing_stop"):
        overshoot = max(0, trigger["level_price"] - result["avg_exit_price"]) * qty * CONTRACT_MULTIPLIER
    return {"status": "closed", "reason": trigger["action"],
                       "exit_at": result["fills"][-1]["ts"], "pnl_1x": round(pnl, 6),
                       "pnl_1_5x": round(pnl - .5 * (entry_friction + exit_friction), 6),
                       "stop_overshoot_dollars": overshoot, "provenance": result["provenance"]}


def full_quote_path(tape, start, end):
    """Count uninterrupted usable observations through end, independent of early exits."""
    last = start
    for i in range(bisect_left(tape.times, start), len(tape.times)):
        at = tape.times[i]
        if tape.ticks[i] is None or at - last > MAX_GAP:
            return False
        if at >= end:
            return True
        last = at
    return False


def scan_exit_pair(tape, fill, qty, levels, checks, close, arm_profit):
    """Observe triggers only at recorded checks; execute after modeled sell latency."""
    path = []
    complete = False
    horizon = fill["at"] + HORIZON
    for at, usable in checks:
        if at <= fill["at"]:
            continue
        if at >= close or not usable:
            break
        tick = tape.preceding(at)
        if tick is None:
            break
        # Depth at the trigger is immaterial. The real depth check is at arrival.
        path.append(replace(tick, ts=at.isoformat(), bid_size=qty))
        if at >= horizon:
            complete = True
            break
    pair = {}
    for policy in ("current", "patient"):
        trigger = replay_exit_path({"entry_price": fill["price"]}, levels, path, model=MODEL,
                                   qty=qty, trigger_source="bid", roll_enabled=policy == "patient",
                                   arm_profit_pct=arm_profit, force_exit_at_end=complete)["trigger"]
        outcome = {"status": "unresolved_scan_exit"}
        if trigger:
            at = _time(trigger["ts"])
            arrival = at + timedelta(milliseconds=MODEL.latency_ms)
            i = bisect_left(tape.times, arrival)
            if i < len(tape.times) and tape.times[i] < close and tape.times[i] - arrival <= MAX_GAP:
                tick = tape.ticks[i]
                if tick:
                    sell = simulate_fill("sell", tick.quote(), qty, MODEL)
                    if sell["status"] == "filled":
                        leg = {**sell, "index": 0, "qty": qty, "ts": tick.ts}
                        result = {"proceeds": sell["cash"], "fills": [leg], "trigger": trigger,
                                  "avg_exit_price": sell["price"], "provenance": tick.provenance}
                        outcome = economics(fill, qty, result, [tick])
                        outcome["trigger_at"] = at
            if outcome["status"] != "closed":
                outcome["status"] = "unresolved_scan_execution"
        pair[policy] = outcome
    return pair
