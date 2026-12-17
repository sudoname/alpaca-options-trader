"""Value a closed-bar mean-reversion schedule on recorded option quotes."""

from datetime import datetime
from math import isfinite

from mean_reversion_replay import replay
from research_replay import simulate_fill


def _date(ts):
    """Calendar date of an ISO timestamp; accepts a trailing 'Z' on Python 3.10."""
    return datetime.fromisoformat(str(ts).replace("Z", "+00:00")).date()


def replay_options(bars, strategy, contracts, quotes, model, *, quantity=1):
    """Compare signals using archived decisions and executable contract quotes.

    ``contracts`` maps entry timestamps to contract symbols selected by that
    timestamp. ``quotes`` maps (timestamp, contract) to synchronized NBBO
    snapshots with bid, ask, displayed depth and quote age in seconds.
    No option mark is inferred from the underlying bar. A missing exit
    leaves the modeled position unresolved.
    """
    if type(quantity) is not int or quantity < 1:
        raise ValueError("quantity must be a positive integer")
    schedule = replay(bars, strategy)
    windows = [(trade["entry"], trade["exit"]) for trade in schedule["trades"]]
    if schedule["open_position"]:
        windows.append((schedule["open_position"][0], None))

    def fill(at, symbol, side, size):
        quote = quotes.get((at, symbol))
        if quote is None:
            return {"status": "missing_quote", "filled_qty": 0}
        fields = ('bid', 'ask', 'bid_size', 'ask_size', 'quote_age_s')
        if any(not isinstance(quote.get(k), (float, int)) or not isfinite(quote[k])
               for k in fields):
            return {"status": "invalid_quote", "filled_qty": 0}
        if not 0 < quote['bid'] <= quote['ask'] or min(quote[k] for k in fields[2:]) < 0:
            return {"status": "invalid_quote", "filled_qty": 0}
        return simulate_fill(side, quote, size, model)

    rows = []
    for entry, exit_time in windows:
        symbol = contracts.get(entry)
        row = {"contract": symbol, "entry": entry, "exit": exit_time, "net_usd": None}
        rows.append(row)
        if not symbol:
            row["status"] = "missing_selection"
            continue
        purchase = fill(entry, symbol, "buy", quantity)
        row["purchase"] = purchase
        opened = purchase["filled_qty"]
        if not opened:
            row["status"] = "entry_" + purchase["status"]
            continue
        if exit_time is None:
            row.update(status="open", remaining_contracts=opened)
            continue
        sale = fill(exit_time, symbol, "sell", opened)
        remaining = opened - sale["filled_qty"]
        row.update(sale=sale, remaining_contracts=remaining)
        if remaining:
            row["status"] = "exit_" + sale["status"]
            continue
        days = (_date(exit_time) - _date(entry)).days
        carry = days * opened * model.effective_cost().overnight_carry_per_contract_per_day
        row.update(status="closed", net_usd=round(purchase["cash"] + sale["cash"] - carry, 6))

    return {"strategy": strategy, "ledger": rows, "pending_signal": schedule["pending_signal"],
            "evidence": "recorded_option_quotes", "promotion": "BLOCK"}
