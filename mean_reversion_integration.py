"""Causal mean-reversion options integration. Research only; no broker calls.

Selects one option contract per schedule entry using only quote ticks captured
at or before the decision timestamp (quote_capture.py JSONL files), applies
fail-closed research risk limits, values the surviving schedule on the
recorded quotes through ``mean_reversion_options.replay_options``, and keeps
idempotent per-contract books in the shadow ledger. A chronological
walk-forward baseline runs on the underlying bars with an embargo gap and
train-only preprocessing. Promotion is mechanically blocked.
"""
import argparse
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from math import exp, isfinite

from cost_model import CostModel
from mean_reversion_ledger import Ledger, decision_id
from mean_reversion_options import replay_options
from mean_reversion_replay import Bar, replay
from mean_reversion_research import signals
from research_replay import ExecutionModel

OCC_SYMBOL = re.compile(r"[A-Z]{1,5}\d{6,7}[CP]\d{8}")
QUOTE_FIELDS = ("bid", "ask", "bid_size", "ask_size", "quote_age_s")


def occ_right(symbol):
    """'C' or 'P' from an OCC option symbol."""
    return symbol[-9]


def _moment(ts):
    moment = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def load_ticks(quotes_dir):
    """Load quote_capture JSONL tick files into per-contract sorted series."""
    ticks = {}
    for name in sorted(os.listdir(quotes_dir)):
        if not name.endswith(".jsonl"):
            continue
        symbol = name[: -len(".jsonl")]
        if not OCC_SYMBOL.fullmatch(symbol):
            raise ValueError(f"not an OCC option tick file: {name}")
        with open(os.path.join(quotes_dir, name), encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        for row in rows:
            if row.get("symbol") not in (None, symbol):
                raise ValueError(f"tick symbol mismatch in {name}")
        ticks[symbol] = sorted(rows, key=lambda row: _moment(row["ts"]))
    return ticks


def _executable(tick):
    for key in QUOTE_FIELDS:
        value = tick.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not isfinite(value):
            return False
    return (0 < tick["bid"] <= tick["ask"]
            and min(tick["bid_size"], tick["ask_size"], tick["quote_age_s"]) >= 0)


def causal_quote(series, at):
    """Latest executable tick at or before ``at``, aged to the decision time.

    Never looks past the decision timestamp; the tick's recorded quote age is
    extended by the time elapsed since capture, so staleness stays honest.
    """
    moment, chosen, chosen_ts = _moment(at), None, None
    for tick in series:
        ts = _moment(tick["ts"])
        if ts > moment:
            break
        if _executable(tick):
            chosen, chosen_ts = tick, ts
    if chosen is None:
        return None
    return dict(bid=float(chosen["bid"]), ask=float(chosen["ask"]),
                bid_size=float(chosen["bid_size"]),
                ask_size=float(chosen["ask_size"]),
                quote_age_s=float(chosen["quote_age_s"])
                + (moment - chosen_ts).total_seconds(),
                source_ts=chosen["ts"])


def select_contract(ticks, at, *, right="C"):
    """Causal selection: freshest effective quote wins; ties go to the
    tightest relative spread, then the lexicographically first symbol."""
    best = None
    for symbol in sorted(ticks):
        if occ_right(symbol) != right:
            continue
        quote = causal_quote(ticks[symbol], at)
        if quote is None:
            continue
        mid = (quote["bid"] + quote["ask"]) / 2
        key = (quote["quote_age_s"], (quote["ask"] - quote["bid"]) / mid, symbol)
        if best is None or key < best[0]:
            best = (key, symbol, quote)
    return (best[1], best[2]) if best else (None, None)


@dataclass(frozen=True)
class RiskLimits:
    """Research-side pre-trade checks mirroring the live engine's env knobs
    (MAX_BUDGET_PER_TRADE, MAX_SPREAD_PCT). Fail closed: no causal executable
    quote, or any breached limit, blocks the entry."""
    max_budget_per_trade: float = 500.0
    max_spread_pct: float = 15.0
    max_quote_age_s: float = 60.0

    def __post_init__(self):
        values = (self.max_budget_per_trade, self.max_spread_pct, self.max_quote_age_s)
        if not all(isfinite(x) and x > 0 for x in values):
            raise ValueError("invalid risk limits")

    def check(self, quote, quantity, model):
        """Reasons the entry is blocked; empty means allowed."""
        if quote is None:
            return ["no_causal_executable_quote"]
        reasons = []
        entry = CostModel(model.effective_cost()).estimate_fill(
            "buy", quote["bid"], quote["ask"], qty=quantity)
        outlay = -entry["cash"]
        if outlay > self.max_budget_per_trade:
            reasons.append(f"budget_{outlay:.2f}_over_{self.max_budget_per_trade}")
        spread_pct = (quote["ask"] - quote["bid"]) / ((quote["ask"] + quote["bid"]) / 2) * 100
        if spread_pct > self.max_spread_pct:
            reasons.append(f"spread_{spread_pct:.2f}pct_over_{self.max_spread_pct}")
        if quote["quote_age_s"] > self.max_quote_age_s:
            reasons.append(f"quote_age_{quote['quote_age_s']:.1f}s_over_{self.max_quote_age_s}")
        return reasons


def run_replay(bars, strategy, ticks, model, limits, *, quantity=1, right="C"):
    """Causally select a contract per entry, apply fail-closed risk limits,
    and value the surviving schedule on the captured quotes. Blocked entries
    stay out of the contracts map, so the options replay reports them as
    ``missing_selection`` while ``blocked`` carries the reasons."""
    schedule = replay(bars, strategy)
    windows = [(trade["entry"], trade["exit"]) for trade in schedule["trades"]]
    if schedule["open_position"]:
        windows.append((schedule["open_position"][0], None))
    contracts, quotes, selections, blocked = {}, {}, [], []
    for entry, exit_time in windows:
        symbol, quote = select_contract(ticks, entry, right=right)
        reasons = limits.check(quote, quantity, model)
        if reasons:
            blocked.append(dict(entry=entry, contract=symbol, reasons=reasons))
            continue
        contracts[entry] = symbol
        quotes[(entry, symbol)] = quote
        selections.append(dict(entry=entry, contract=symbol,
                               quote_ts=quote["source_ts"]))
        if exit_time is not None:
            exit_quote = causal_quote(ticks[symbol], exit_time)
            if exit_quote is not None:
                quotes[(exit_time, symbol)] = exit_quote
    report = replay_options(bars, strategy, contracts, quotes, model,
                            quantity=quantity)
    report.update(quantity=quantity, scenario=model.name,
                  selections=selections, blocked=blocked)
    return report


def protocol_hash(report, model, limits):
    cost = model.effective_cost()
    return hashlib.sha256(json.dumps(
        [report["strategy"], report["quantity"], model.name,
         model.max_quote_age_s, model.max_participation, model.spread_widen_frac,
         cost.slippage_per_contract, cost.occ_fee_per_contract,
         cost.commission_per_contract, cost.overnight_carry_per_contract_per_day,
         limits.max_budget_per_trade, limits.max_spread_pct,
         limits.max_quote_age_s],
        separators=(",", ":")).encode()).hexdigest()


def record_run(ledger, report, model, limits):
    """Write one replay report into the shadow ledger as an idempotent cohort.

    Re-recording the same report writes zero new events; a conflicting payload
    for an existing identity raises. Returns the count of new events.
    """
    strategy, cohort = report["strategy"], protocol_hash(report, model, limits)
    written = 0

    def event(instrument, kind, ts, payload, suffix):
        nonlocal written
        written += ledger.record(strategy, instrument, kind, ts, payload,
                                 decision_id(strategy, instrument,
                                             f"{ts}:{suffix}", cohort))

    for miss in report["blocked"]:
        event(miss["contract"] or "UNSELECTED", "abstain", miss["entry"],
              dict(reasons=miss["reasons"]), "blocked")
    for row in report["ledger"]:
        if row["status"] == "missing_selection":
            continue  # blocked entries are already ledgered as abstains
        symbol = row["contract"]
        event(symbol, "decision", row["entry"],
              dict(action="enter", contract=symbol), "decision")
        event(symbol, "intent", row["entry"],
              dict(side="buy", quantity=report["quantity"]), "intent")
        purchase = row["purchase"]
        if not purchase["filled_qty"]:
            event(symbol, "abstain", row["entry"], dict(status=row["status"]),
                  "entry-miss")
            continue
        event(symbol, "fill", row["entry"],
              dict(side="buy", **{k: purchase[k] for k in
                                  ("filled_qty", "price", "fees", "cash")}),
              "fill-entry")
        if row["status"] == "open":
            event(symbol, "mark", row["entry"],
                  dict(status="open",
                       remaining_contracts=row["remaining_contracts"]), "mark")
            continue
        sale = row["sale"]
        if sale["filled_qty"]:
            event(symbol, "fill", row["exit"],
                  dict(side="sell", **{k: sale[k] for k in
                                       ("filled_qty", "price", "fees", "cash")}),
                  "fill-exit")
        if row["status"] != "closed":
            event(symbol, "abstain", row["exit"],
                  dict(status=row["status"],
                       remaining_contracts=row["remaining_contracts"]),
                  "exit-miss")
    return written


def accounting(path):
    """Rebuild per-strategy/contract books read-only from the shadow ledger.

    Cash is in dollars from recorded fill cash flows; when a book is flat,
    realized equals cash and matches the replay's net for the same cohort.
    """
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT strategy,instrument,kind,ts,payload "
                          "FROM events ORDER BY ts,kind,id").fetchall()
    books = {}
    for strategy, instrument, kind, _, payload in rows:
        book = books.setdefault((strategy, instrument), dict(
            strategy=strategy, instrument=instrument, position=0, cash=0.0,
            fees=0.0, decisions=0, fills=0, marks=0, abstains=0))
        event = json.loads(payload)
        if kind == "decision":
            book["decisions"] += 1
        elif kind == "fill":
            signed = event["filled_qty"] if event["side"] == "buy" else -event["filled_qty"]
            book["position"] += signed
            book["cash"] += event["cash"]
            book["fees"] += event["fees"]
            book["fills"] += 1
        elif kind == "mark":
            book["marks"] += 1
        elif kind == "abstain":
            book["abstains"] += 1
    for book in books.values():
        book["realized"] = round(book["cash"], 6) if book["position"] == 0 else None
    return sorted(books.values(), key=lambda b: (b["strategy"], b["instrument"]))


def _features(bars, i):
    """Features for the decision at bar ``i`` from bars up to ``i`` only."""
    closes = [bar.close for bar in bars[: i + 1]]
    r1 = closes[-1] / closes[-2] - 1 if i >= 1 else 0.0
    r5 = closes[-1] / closes[-6] - 1 if i >= 5 else 0.0
    span = bars[i].high - bars[i].low
    position = (bars[i].close - bars[i].low) / span if span else 0.5
    return [r1, r5, position]


def _fit_logistic(rows, labels, *, epochs=300, lr=0.5):
    weights = [0.0] * (len(rows[0]) + 1)
    n = len(rows)
    for _ in range(epochs):
        grad = [0.0] * len(weights)
        for row, label in zip(rows, labels):
            z = weights[0] + sum(w * x for w, x in zip(weights[1:], row))
            error = 1 / (1 + exp(-max(-30.0, min(30.0, z)))) - label
            grad[0] += error
            for j, x in enumerate(row):
                grad[j + 1] += error * x
        weights = [w - lr * g / n for w, g in zip(weights, grad)]
    return weights


def _accuracy(predicted, actual):
    return sum(p == a for p, a in zip(predicted, actual)) / len(actual)


def walk_forward(bars, strategy, *, folds=3, embargo=1):
    """Chronological expanding-window validation with an embargo gap.

    The decision at bar i is labeled by the sign of open[i+2]-open[i+1] (the
    next-open execution convention), so labels never use data unavailable at
    decision time. Scaler statistics and the logistic model are fit on the
    train slice only; baselines are the registered rule and the train-majority
    class. Validation runs on the underlying-bar proxy: promotion stays BLOCK.
    """
    labeled = len(bars) - 2
    if folds < 2 or labeled < (folds + 1) * 4:
        raise ValueError("not enough labeled bars for the requested folds")
    features = [_features(bars, i) for i in range(labeled)]
    labels = [1 if bars[i + 2].open > bars[i + 1].open else 0
              for i in range(labeled)]
    high, low, close, rule = [], [], [], []
    for bar in bars[:labeled]:
        high.append(bar.high); low.append(bar.low); close.append(bar.close)
        flags = signals(high, low, close)
        entry = (flags["williams_entry"] and flags["triple_entry"]
                 if strategy == "combined" else flags[strategy + "_entry"])
        rule.append(int(entry))
    edges = [labeled * j // (folds + 1) for j in range(folds + 2)]
    results = []
    for k in range(folds):
        train = list(range(edges[k + 1] - embargo))
        test = list(range(edges[k + 1], edges[k + 2]))
        means = [sum(features[i][j] for i in train) / len(train)
                 for j in range(len(features[0]))]
        stds = []
        for j, mean in enumerate(means):
            var = sum((features[i][j] - mean) ** 2 for i in train) / len(train)
            stds.append(var ** 0.5 or 1.0)
        scale = lambda i: [(features[i][j] - means[j]) / stds[j]
                           for j in range(len(means))]
        weights = _fit_logistic([scale(i) for i in train],
                                [labels[i] for i in train])
        model_pred = [int(weights[0] + sum(w * x for w, x in
                                           zip(weights[1:], scale(i))) >= 0)
                      for i in test]
        majority = int(sum(labels[i] for i in train) * 2 >= len(train))
        actual = [labels[i] for i in test]
        results.append(dict(
            train=[0, len(train)], embargo=embargo,
            test=[test[0], test[-1] + 1], scaler_mean=means,
            accuracy_model=_accuracy(model_pred, actual),
            accuracy_rule=_accuracy([rule[i] for i in test], actual),
            accuracy_majority=_accuracy([majority] * len(test), actual)))
    return dict(strategy=strategy, labeled_bars=labeled, folds=results,
                promotion="BLOCK",
                reasons=["validation runs on the underlying-bar proxy, not "
                         "executable option quotes",
                         "nn/lightgbm exist only as ledger arm names; no "
                         "model families are implemented in this repository"])


def promotion_gate(report, validation=None):
    """Mechanical promotion verdict. Always BLOCK, naming the missing evidence."""
    reasons = ["forward-captured indicative quotes only; historical OPRA "
               "quotes are not entitled"]
    if report.get("evidence") != "recorded_option_quotes":
        reasons.append("replay evidence is not recorded option quotes")
    if validation is None:
        reasons.append("no chronological walk-forward validation was supplied")
    reasons.append("nn/lightgbm exist only as ledger arm names; no model "
                   "families are implemented")
    reasons.append("no paper or live submission path is exercised by this "
                   "research tooling")
    return dict(promotion="BLOCK", reasons=reasons)


def load_bars(path):
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)
    return [Bar(row["timestamp"], row["open"], row["high"], row["low"],
                row["close"]) for row in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Causal captured-quote replay for the mean-reversion "
                    "research layer. Offline only: reads local files, never "
                    "a broker.")
    parser.add_argument("--bars", help="JSON list of underlying OHLC bars")
    parser.add_argument("--quotes-dir", help="quote_capture JSONL directory")
    parser.add_argument("--strategy", default="williams",
                        choices=("williams", "triple", "combined"))
    parser.add_argument("--quantity", type=int, default=1)
    parser.add_argument("--db", default=None,
                        help="record the run into this shadow ledger")
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--status", action="store_true",
                        help="print rebuilt books for --db and exit")
    args = parser.parse_args(argv)

    if args.status:
        if not args.db:
            parser.error("--status requires --db")
        print(json.dumps(dict(books=accounting(args.db)), indent=2))
        return 0
    if not args.bars or not args.quotes_dir:
        parser.error("--bars and --quotes-dir are required")
    bars = load_bars(args.bars)
    model, limits = ExecutionModel(), RiskLimits()
    report = run_replay(bars, args.strategy, load_ticks(args.quotes_dir),
                        model, limits, quantity=args.quantity)
    validation = walk_forward(bars, args.strategy) if args.walk_forward else None
    out = dict(report=report, gate=promotion_gate(report, validation))
    if validation is not None:
        out["walk_forward"] = validation
    if args.db:
        out["recorded_events"] = record_run(Ledger(args.db), report, model, limits)
        out["books"] = accounting(args.db)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
