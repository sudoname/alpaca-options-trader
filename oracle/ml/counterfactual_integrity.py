"""Research-only fixed-horizon long-option counterfactuals."""
from datetime import datetime, timedelta
import math

def timestamp(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t

def evaluate(decision, quotes, *, horizon_seconds=3600, tolerance_seconds=10,
             fee_per_side=0.65, slippage=0.01, allowed_provenance=("opra",)):
    """Use observed ask and bid, never midpoint or underlying fallback.

    Quotes must carry contract, ts, observed_at, bid, ask, bid_size, ask_size,
    provenance. Only quotes whose provenance is in allowed_provenance are used,
    and the provenance actually consumed is recorded in the result so indicative
    feeds are never silently presented as consolidated OPRA evidence.
    This is a hypothetical execution, not broker evidence.
    """
    if not all(math.isfinite(x) and x >= 0 for x in
               (fee_per_side, slippage, tolerance_seconds)) or horizon_seconds <= 0:
        raise ValueError("invalid assumptions")
    allowed = frozenset(allowed_provenance)
    if not allowed:
        raise ValueError("allowed_provenance must be nonempty")
    start = timestamp(decision["decision_at"])
    qty = decision["qty"]
    if type(qty) is not int or qty <= 0:
        raise ValueError("invalid quantity")
    multiplier = decision.get("multiplier", 100)
    if (isinstance(multiplier, bool) or not isinstance(multiplier, (int, float))
            or not math.isfinite(multiplier) or multiplier <= 0):
        raise ValueError("invalid multiplier")
    def usable(q):
        try:
            t, observed = timestamp(q["ts"]), timestamp(q["observed_at"])
            bid, ask = float(q["bid"]), float(q["ask"])
            return (q["contract"] == decision["contract"] and
                    q.get("provenance") in allowed and
                    0 <= (observed-t).total_seconds() <= tolerance_seconds and
                    math.isfinite(bid) and math.isfinite(ask) and 0 <= bid <= ask and ask > 0)
        except (KeyError, ValueError, TypeError):
            return False
    valid = sorted((q for q in quotes if usable(q)), key=lambda q: timestamp(q["observed_at"]))
    def pick(target, side):
        for q in valid:
            lag = (timestamp(q["observed_at"])-target).total_seconds()
            if 0 <= lag <= tolerance_seconds:
                try:
                    if float(q[side+"_size"]) >= qty:
                        return q
                except (KeyError, ValueError, TypeError):
                    continue
        return None
    entry = pick(start, "ask")
    if entry is None:
        return {"state":"unresolved","reason":"entry_quote_or_depth_missing",
                "decision_at":decision["decision_at"],
                "usable_quotes":len(valid),"quotes_supplied":len(quotes)}
    target = timestamp(entry["observed_at"]) + timedelta(seconds=horizon_seconds)
    exit = pick(target, "bid")
    if exit is None:
        return {"state":"unresolved","reason":"fixed_horizon_exit_missing",
                "decision_at":decision["decision_at"],
                "entry_at":entry["observed_at"],"target_exit_at":target.isoformat(),
                "usable_quotes":len(valid),"quotes_supplied":len(quotes)}
    buy = float(entry["ask"])+slippage
    sell = max(0.0,float(exit["bid"])-slippage)
    gross = (sell-buy)*multiplier*qty
    fees = 2*fee_per_side*qty
    provs = sorted({entry.get("provenance"), exit.get("provenance")})
    grade = "consolidated_feed_replay" if set(provs) <= {"opra"} else "indicative_feed_replay"
    return {"state":"quote_replayed", "entry_at":entry["observed_at"],
            "exit_at":exit["observed_at"], "gross_usd":gross,
            "fees_usd":fees,"net_usd":gross-fees,
            "net_pct":100*(gross-fees)/(buy*multiplier*qty),
            "multiplier":multiplier,"quote_provenance":provs,
            "evidence_grade":grade,
            "evidence":"hypothetical fixed-horizon execution; not broker fill"}
