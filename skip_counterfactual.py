"""
SKIP counterfactual resolver.

A SKIP decision (the bot declined a setup: EV-gate / portfolio / risk / budget /
duplicate) has no fill, so it cannot have a realized P/L. To give the abstention
class a learnable label we attach a *counterfactual* outcome: the signed forward
return the WOULD-BE position would have earned, i.e. the forward underlying move
in the direction we declined.

    CALL skip -> (now - entry) / entry * 100     (the foregone call's return)
    PUT  skip -> (entry - now) / entry * 100     (the foregone put's return)

Read as "what we left on the table": positive means the trade we skipped would
have gained, negative means skipping avoided a loss. Downstream consumers that
want a "skip was correct" reward simply negate it; the stored value is the raw
counterfactual P/L of the foregone trade.

The episode row already carries the would-be direction (`rule_action`) and the
underlying price at decision time (`features.raw.underlying_price`, stamped by
the shadow recorder). After `horizon_min` wall-clock minutes the resolver fetches
the current underlying price and records the counterfactual as the row's outcome
(`gross_pnl_pct == net_pnl_pct`, since a skip has no execution cost).

Option-repriced path: when the row's features carry a ``capskip`` block with the
would-be `contract` (OCC symbol) and `entry_ask` (stamped by the scheduler's
blocked-entry capture) AND an `option_price_fn` is supplied, the resolver
reprices the *option itself* -- entry at the recorded ask, exit at the current
quote mid -- and records `outcome="skip_resolved_option"`. That counterfactual
lives in the same P&L space as traded option episodes and is directly comparable
to realized returns. The underlying-space `skip_resolved` outcome remains the
fallback when the block is absent or the option can no longer be quoted (e.g.
expired contract), so no due row is ever left stuck.

Pure stdlib + the EpisodeStore interface; the math is fully testable with no
network (inject a stub `price_fn`). Every step is defensive: a single bad row
never aborts the batch.
"""

from datetime import datetime
import json
from typing import Callable, Dict, List, Optional


def counterfactual_return(direction, entry_px, now_px) -> Optional[float]:
    """Signed forward return (%) of the WOULD-BE position (the foregone trade).

    CALL: (now - entry) / entry * 100; PUT: (entry - now) / entry * 100. Positive
    means the skipped trade would have gained, negative means skipping avoided a
    loss. Returns None on missing/non-positive entry, missing now price, or an
    unrecognised direction.
    """
    try:
        entry = float(entry_px)
        now = float(now_px)
    except (TypeError, ValueError):
        return None
    if entry <= 0 or now <= 0:
        return None
    d = str(direction or "").upper()
    if d == "CALL":
        return (now - entry) / entry * 100.0
    if d == "PUT":
        return (entry - now) / entry * 100.0
    return None


def _entry_price_from_features(features_json) -> Optional[float]:
    """Pull features.raw.underlying_price out of a stored features blob."""
    try:
        feats = features_json if isinstance(features_json, dict) else json.loads(features_json)
    except (TypeError, ValueError):
        return None
    raw = (feats or {}).get("raw") or {}
    px = raw.get("underlying_price")
    try:
        return float(px) if px is not None else None
    except (TypeError, ValueError):
        return None


def _age_minutes(created_at, now: datetime) -> Optional[float]:
    """Minutes elapsed between an ISO `created_at` and `now` (None if unparsable)."""
    if not created_at:
        return None
    try:
        ts = datetime.fromisoformat(str(created_at))
    except ValueError:
        return None
    # Compare on the same naive/aware footing as `now`.
    if ts.tzinfo is not None and now.tzinfo is None:
        ts = ts.replace(tzinfo=None)
    elif ts.tzinfo is None and now.tzinfo is not None:
        ts = ts.replace(tzinfo=now.tzinfo)
    return (now - ts).total_seconds() / 60.0


def resolve_due_skips(
    store,
    price_fn: Callable[[str], Optional[float]],
    horizon_min: float = 390.0,
    now: Optional[datetime] = None,
    option_price_fn: Optional[Callable[[str], object]] = None,
) -> int:
    """Resolve open SKIP rows older than `horizon_min` with a counterfactual.

    For each due row: if the features carry a ``capskip`` block (contract +
    entry_ask) and `option_price_fn` is supplied, reprice the option (entry at
    the recorded ask, exit at the current quote mid) and record
    `skip_resolved_option` -- same P&L space as traded episodes. Otherwise fall
    back to the underlying-space forward return via `price_fn` and record
    `skip_resolved`. Returns the number resolved.

    `option_price_fn` takes an OCC symbol and returns a quote (dict with
    bid/ask/mid, or a bare number); `_exit_mid_from_quote` normalises it.
    """
    # Local import: capskip_cf is pure stdlib and does not import this module.
    from capskip_cf import _capskip_block, _exit_mid_from_quote, option_cf_return

    now = now or datetime.now()
    try:
        rows: List[Dict] = store.open_skips()
    except Exception:
        return 0

    resolved = 0
    price_cache: Dict[str, Optional[float]] = {}
    opt_cache: Dict[str, Optional[float]] = {}
    for row in rows:
        try:
            # The option-repriced cap-skip class (mode='cap-skip-cf') is resolved
            # by capskip_cf against the contract, not the underlying move; leave
            # those rows for that resolver.
            if row.get("mode") == "cap-skip-cf":
                continue
            age = _age_minutes(row.get("created_at"), now)
            if age is None or age < horizon_min:
                continue

            # --- option-repriced path (preferred when available) ---------- #
            if option_price_fn is not None:
                block = _capskip_block(row.get("features_json")) or {}
                contract = block.get("contract")
                entry_ask = block.get("entry_ask")
                if contract and entry_ask is not None:
                    if contract not in opt_cache:
                        try:
                            opt_cache[contract] = _exit_mid_from_quote(
                                option_price_fn(contract))
                        except Exception:
                            opt_cache[contract] = None
                    exit_mid = opt_cache[contract]
                    cf_opt = option_cf_return(entry_ask, exit_mid)
                    if cf_opt is not None:
                        ok = store.record_outcome(
                            row.get("decision_id"),
                            exit_price=exit_mid,
                            gross_pnl_pct=cf_opt,
                            net_pnl_pct=cf_opt,
                            net_pnl_dollars=0.0,
                            hold_days=int(round(horizon_min / 390.0)) or 1,
                            outcome="skip_resolved_option",
                            closed_at=now.isoformat(),
                        )
                        if ok:
                            resolved += 1
                        continue
                    # Reprice failed (expired/unquotable contract or bad ask):
                    # fall through to the underlying-space fallback so the row
                    # is never left stuck open.

            entry = _entry_price_from_features(row.get("features_json"))
            if entry is None:
                continue
            underlying = row.get("underlying")
            if not underlying:
                continue
            if underlying not in price_cache:
                try:
                    price_cache[underlying] = price_fn(underlying)
                except Exception:
                    price_cache[underlying] = None
            now_px = price_cache[underlying]
            cf = counterfactual_return(row.get("rule_action"), entry, now_px)
            if cf is None:
                continue
            ok = store.record_outcome(
                row.get("decision_id"),
                exit_price=now_px,
                gross_pnl_pct=cf,
                net_pnl_pct=cf,
                net_pnl_dollars=0.0,
                hold_days=int(round(horizon_min / 390.0)) or 1,
                outcome="skip_resolved",
                closed_at=now.isoformat(),
            )
            if ok:
                resolved += 1
        except Exception:
            continue
    return resolved


# --------------------------------------------------------------------------- #
# Self-test (no creds, no network)
# --------------------------------------------------------------------------- #
def _self_test() -> int:
    from datetime import timedelta
    from episode_store import EpisodeStore

    ok = True

    # --- pure math (would-be position return) ----------------------------- #
    if not (counterfactual_return("CALL", 100.0, 105.0) > 0):
        print("FAIL: CALL would-be return should be positive when price rises"); ok = False
    if not (counterfactual_return("CALL", 100.0, 95.0) < 0):
        print("FAIL: CALL would-be return should be negative when price falls"); ok = False
    if not (counterfactual_return("PUT", 100.0, 95.0) > 0):
        print("FAIL: PUT would-be return should be positive when price falls"); ok = False
    if not (counterfactual_return("PUT", 100.0, 105.0) < 0):
        print("FAIL: PUT would-be return should be negative when price rises"); ok = False
    for bad in (
        counterfactual_return("CALL", None, 105.0),
        counterfactual_return("CALL", 0.0, 105.0),
        counterfactual_return("CALL", 100.0, None),
        counterfactual_return("HOLD", 100.0, 105.0),
    ):
        if bad is not None:
            print("FAIL: bad input should be None", bad); ok = False

    # --- resolver against a temp store ------------------------------------ #
    store = EpisodeStore(":memory:")

    def feats(px):
        return {"feature_version": "t", "raw": {"underlying_price": px}, "state_key": "k"}

    # An old CALL skip on SPY (entry 100); price now 90 -> foregone call -10%.
    old_skip = store.log_decision(
        symbol="SPY", underlying="SPY", strat="t", features=feats(100.0),
        quote=None, modeled_cost=None, rule_action="CALL", rule_confidence=0.0,
        gate=None, chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )
    # Backdate created_at well past the horizon.
    store.conn.execute(
        "UPDATE episodes SET created_at=? WHERE decision_id=?",
        ((datetime.now() - timedelta(minutes=500)).isoformat(), old_skip),
    )
    store.conn.commit()

    # A too-recent skip should be left open.
    fresh_skip = store.log_decision(
        symbol="QQQ", underlying="QQQ", strat="t", features=feats(100.0),
        quote=None, modeled_cost=None, rule_action="PUT", rule_confidence=0.0,
        gate=None, chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )

    # A real (non-SKIP) open decision must be untouched.
    real = store.log_decision(
        symbol="IWM", underlying="IWM", strat="t", features=feats(100.0),
        quote=None, modeled_cost=None, rule_action="CALL", rule_confidence=0.0,
        gate=None, chosen_action="CALL", qty=1, mode="1DTE",
    )

    prices = {"SPY": 90.0, "QQQ": 110.0, "IWM": 105.0}
    n = resolve_due_skips(store, lambda s: prices.get(s), horizon_min=390)
    if n != 1:
        print("FAIL: exactly one due skip should resolve", n); ok = False

    rows = {r["decision_id"]: r for r in store._rows("SELECT * FROM episodes")}
    if rows[old_skip]["outcome"] != "skip_resolved":
        print("FAIL: old skip should be resolved"); ok = False
    if abs((rows[old_skip]["net_pnl_pct"] or 0) - (-10.0)) > 1e-9:
        print("FAIL: CALL would-be return for price 100->90 should be -10%",
              rows[old_skip]["net_pnl_pct"]); ok = False
    if rows[fresh_skip]["outcome"] is not None:
        print("FAIL: fresh skip should stay open"); ok = False
    if rows[real]["outcome"] is not None:
        print("FAIL: non-skip decision must not be resolved here"); ok = False

    # Missing entry price -> skipped, not crashed.
    no_px = store.log_decision(
        symbol="DIA", underlying="DIA", strat="t",
        features={"raw": {}}, quote=None, modeled_cost=None,
        rule_action="CALL", rule_confidence=0.0, gate=None,
        chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )
    store.conn.execute(
        "UPDATE episodes SET created_at=? WHERE decision_id=?",
        ((datetime.now() - timedelta(minutes=500)).isoformat(), no_px),
    )
    store.conn.commit()
    n2 = resolve_due_skips(store, lambda s: 100.0, horizon_min=390)
    if n2 != 0:
        print("FAIL: row with no entry price should not resolve", n2); ok = False

    # --- option-repriced path --------------------------------------------- #
    def feats_opt(px, contract, ask):
        f = feats(px)
        f["capskip"] = {"entry_ask": ask, "direction": "call",
                        "contract": contract, "blocked": True}
        return f

    def backdate(did):
        store.conn.execute(
            "UPDATE episodes SET created_at=? WHERE decision_id=?",
            ((datetime.now() - timedelta(minutes=500)).isoformat(), did),
        )
        store.conn.commit()

    # Blocked row carrying the contract + entry ask: resolves in OPTION space
    # (ask 2.00 -> mid 1.50 = -25%), not the underlying move (100 -> 110 = +10%).
    opt_skip = store.log_decision(
        symbol="SPY260101C00500000", underlying="SPY", strat="t",
        features=feats_opt(100.0, "SPY260101C00500000", 2.0),
        quote=None, modeled_cost=None, rule_action="CALL", rule_confidence=0.0,
        gate=None, chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )
    backdate(opt_skip)
    # Same shape, but the contract can no longer be quoted: must fall back to
    # the underlying-space counterfactual instead of staying stuck open.
    dead_skip = store.log_decision(
        symbol="QQQ260101C00400000", underlying="QQQ", strat="t",
        features=feats_opt(100.0, "QQQ260101C00400000", 2.0),
        quote=None, modeled_cost=None, rule_action="PUT", rule_confidence=0.0,
        gate=None, chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )
    backdate(dead_skip)

    quotes = {"SPY260101C00500000": {"bid": 1.4, "ask": 1.6, "mid": 1.5}}
    n3 = resolve_due_skips(
        store, lambda s: prices.get(s), horizon_min=390,
        option_price_fn=lambda c: quotes.get(c),
    )
    if n3 != 2:
        print("FAIL: option skip + fallback skip should both resolve", n3); ok = False
    rows = {r["decision_id"]: r for r in store._rows("SELECT * FROM episodes")}
    if rows[opt_skip]["outcome"] != "skip_resolved_option":
        print("FAIL: contract-carrying skip should resolve in option space",
              rows[opt_skip]["outcome"]); ok = False
    if abs((rows[opt_skip]["net_pnl_pct"] or 0) - (-25.0)) > 1e-9:
        print("FAIL: option CF ask 2.00 -> mid 1.50 should be -25%",
              rows[opt_skip]["net_pnl_pct"]); ok = False
    if rows[dead_skip]["outcome"] != "skip_resolved":
        print("FAIL: unquotable contract should fall back to underlying space",
              rows[dead_skip]["outcome"]); ok = False
    if abs((rows[dead_skip]["net_pnl_pct"] or 0) - (-10.0)) > 1e-9:
        print("FAIL: PUT fallback for 100->110 should be -10%",
              rows[dead_skip]["net_pnl_pct"]); ok = False

    # Without option_price_fn the same capskip-carrying row resolves in
    # underlying space (legacy behaviour unchanged).
    legacy = store.log_decision(
        symbol="IWM260101C00200000", underlying="IWM", strat="t",
        features=feats_opt(100.0, "IWM260101C00200000", 2.0),
        quote=None, modeled_cost=None, rule_action="CALL", rule_confidence=0.0,
        gate=None, chosen_action="SKIP", qty=1, mode="live-paper-blocked",
    )
    backdate(legacy)
    n4 = resolve_due_skips(store, lambda s: prices.get(s), horizon_min=390)
    if n4 != 1:
        print("FAIL: legacy call (no option_price_fn) should resolve one", n4); ok = False
    rows = {r["decision_id"]: r for r in store._rows("SELECT * FROM episodes")}
    if rows[legacy]["outcome"] != "skip_resolved":
        print("FAIL: without option_price_fn outcome stays underlying-space",
              rows[legacy]["outcome"]); ok = False

    store.close()
    print("skip_counterfactual self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    sys.exit(_self_test())
