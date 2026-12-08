"""Research-only fixed-horizon long-option counterfactuals."""
from datetime import datetime, timedelta
import math

def timestamp(value):
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t

def evaluate(decision, quotes, *, horizon_seconds=3600, tolerance_seconds=10,
             fee_per_side=0.65, slippage=0.01):
    """Use observed ask and bid, never midpoint or underlying fallback.

    Quotes must carry contract, ts, observed_at, bid, ask, bid_size, ask_size.
    This is a hypothetical execution, not broker evidence.
    """
    if not all(math.isfinite(x) and x >= 0 for x in
               (fee_per_side, slippage, tolerance_seconds)) or horizon_seconds <= 0:
        raise ValueError("invalid assumptions")
    start = timestamp(decision["decision_at"])
    qty = decision["qty"]
    if type(qty) is not int or qty <= 0:
        raise ValueError("invalid quantity")
    def usable(q):
        try:
            t, observed = timestamp(q["ts"]), timestamp(q["observed_at"])
            bid, ask = float(q["bid"]), float(q["ask"])
            return (q["contract"] == decision["contract"] and
                    q.get("provenance") == "opra" and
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
        return {"state":"unresolved","reason":"entry_quote_or_depth_missing"}
    target = timestamp(entry["observed_at"]) + timedelta(seconds=horizon_seconds)
    exit = pick(target, "bid")
    if exit is None:
        return {"state":"unresolved","reason":"fixed_horizon_exit_missing"}
    buy = float(entry["ask"])+slippage
    sell = max(0.0,float(exit["bid"])-slippage)
    gross = (sell-buy)*100*qty
    fees = 2*fee_per_side*qty
    return {"state":"quote_replayed", "entry_at":entry["observed_at"],
            "exit_at":exit["observed_at"], "gross_usd":gross,
            "fees_usd":fees,"net_usd":gross-fees,
            "net_pct":100*(gross-fees)/(buy*100*qty),
            "evidence":"hypothetical fixed-horizon execution; not broker fill"}
