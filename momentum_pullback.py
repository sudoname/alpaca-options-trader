"""Offline preregistered momentum replay. No trading clients."""

import csv, hashlib, io, json, math, random, sys, html
from pathlib import Path
from collections import defaultdict, Counter
from datetime import date, datetime
from zoneinfo import ZoneInfo
from statistics import mean, pstdev
from types import SimpleNamespace as Obj


ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "momentum_registration.json").read_text(encoding="utf-8"))
CALL = REG["instrument"] == "calls"
SEED = 20261214
SPLITS = {
    "train": ("2000-01-01", "2021-12-31"),
    "validation": ("2022-01-01", "2024-12-31"),
    "holdout": ("2025-01-01", "2026-03-13"),
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def acquire(directory):
    root = Path(directory)
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    require(
        all(
            m.get(k) is True
            for k in [
                "adjusted",
                "point_in_time",
                "includes_delisted",
                "complete_calendar",
            ]
            + (["historical_nbbo", "event_aligned", "complete_chains"] if CALL else [])
        ),
        "missing provenance",
    )
    for k in ["source", "adjustment", "availability", "universe_source"] + (
        ["quote_source"] if CALL else []
    ):
        require(isinstance(m.get(k), str) and m[k].strip(), "missing " + k)

    def rows(name):
        data = (root / name).read_bytes()
        require(digest(data) == m["sha256"][name], "checksum " + name)
        return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))

    days = [r["date"] for r in rows("sessions.csv")]
    require(days and sorted(set(days)) == days, "calendar")
    for d in days:
        date.fromisoformat(d)
    bars = defaultdict(dict)
    quotes = defaultdict(dict)
    idx = {d: i for i, d in enumerate(days)}
    expected = set()
    for r in rows("membership.csv"):
        a, b = idx[r["first"]], idx[r["last"]]
        require(a <= b and r["symbol"], "membership")
        for d in days[a : b + 1]:
            expected.add((d, r["symbol"]))
    require(expected, "empty universe")
    for r in rows("bars.csv"):
        d, s = r["date"], r["symbol"]
        require((d, s) in expected, "unexpected or duplicate bar")
        expected.remove((d, s))
        o, h, l, c = [float(r[k]) for k in ("open", "high", "low", "close")]
        require(0 < l <= min(o, c) <= max(o, c) <= h < math.inf, "OHLC")
        bars[d][s] = Obj(o=o, h=h, l=l, c=c)
    require(not expected, "missing bars: " + str(len(expected)))
    if CALL:
        contracts = {}
        snapshots = {}
        for r in rows("quotes.csv"):
            d, s, event, k = r["date"], r["symbol"], r["event"], r["contract"]
            require(
                d in idx
                and s in bars[d]
                and k
                and r["type"] == "call"
                and r["multiplier"] == "100",
                "contract",
            )
            at, tick, greek = [
                datetime.fromisoformat(r[field].replace("Z", "+00:00"))
                for field in ("event_at", "quote_at", "delta_at")
            ]
            require(all(t.tzinfo for t in (at, tick, greek)), "timezone required")
            local = at.astimezone(ZoneInfo("America/New_York"))
            require(
                str(local.date()) == d
                and "09:30:00" <= local.strftime("%H:%M:%S") <= "16:00:00",
                "outside session",
            )
            if event == "open":
                require(
                    local.strftime("%H:%M:%S") == "09:30:00", "late opening snapshot"
                )
            require(
                snapshots.setdefault((s, d, event), at) == at, "inconsistent snapshot"
            )
            require(
                0 <= (at - tick).total_seconds() <= 1
                and 0 <= (at - greek).total_seconds() <= 60,
                "stale or future quote or delta",
            )
            expiry = date.fromisoformat(r["expiry"])
            require(
                contracts.setdefault(k, (s, expiry)) == (s, expiry), "contract changed"
            )
            book = quotes[d, s, event]
            require(k not in book, "duplicate quote")
            book[k] = Obj(
                id=k,
                expiry=expiry,
                bid=float(r["bid"]),
                ask=float(r["ask"]),
                bs=int(r["bid_size"]),
                az=int(r["ask_size"]),
                delta=float(r["delta"]),
            )
        require(quotes, "missing options")
    return days, bars, quotes, m


def prepare(days, bars):
    histories = {}
    events = defaultdict(list)
    for i, d in enumerate(days):
        for s, b in sorted(bars[d].items()):
            if s not in histories or histories[s][-1].i != i - 1:
                histories[s] = []
            hist = histories[s]
            b.i = i
            prev = hist[-1] if hist else None
            b.tr = (
                max(b.h - b.l, abs(b.h - prev.c), abs(b.l - prev.c))
                if prev
                else b.h - b.l
            )
            hist.append(b)
            n = len(hist)
            if n >= 14:
                b.atr = (
                    mean(x.tr for x in hist[-14:])
                    if n == 14
                    else (13 * prev.atr + b.tr) / 14
                )
            if n >= 20:
                b.ema = (
                    mean(x.c for x in hist)
                    if n == 20
                    else prev.ema + (b.c - prev.ema) * 2 / 21
                )
            if n >= 50:
                b.sma = mean(x.c for x in hist[-50:])
                b.low = min(x.l for x in hist[-10:])
            if n <= 200 or i + 1 == len(days):
                continue
            mom = max(b.c / hist[-j - 1].c - 1 for j in (21, 42, 63))
            if mom < 0.30 - 1e-12:
                continue
            bounce = b.l <= b.ema and b.ema > prev.ema and b.c > max(b.o, b.ema)
            stop = b.l - 0.01
            bucket = (
                d[:7],
                math.floor(mom * 10 + 1e-10),
                math.floor(100 * (1 - stop / b.c) + 1e-10),
            )
            events[days[i + 1]].append(
                Obj(id=d + "/" + s, s=s, stop=stop, bounce=bounce, bucket=bucket)
            )
    return events


def match(events, days):
    pool = defaultdict(list)
    signals = []
    for d in days:
        for e in events.get(d, []):
            if e.bounce:
                signals.append(e)
            else:
                pool[e.bucket].append(e.id)
    for bucket, group in sorted(pool.items()):
        random.Random(f"{SEED}/{bucket}").shuffle(group)
    return {e.id: pool[e.bucket].pop() if pool[e.bucket] else None for e in signals}


def spread(q):
    return 2 * (q.ask - q.bid) / (q.ask + q.bid)


def valid(q):
    return (
        q
        and 0 < q.bid <= q.ask < math.inf
        and min(q.bs, q.az) >= 1
        and spread(q) <= 0.10 + 1e-12
    )


def choose(book, d):
    return min(
        (
            q
            for q in book.values()
            if valid(q)
            and 45 <= (q.expiry - date.fromisoformat(d)).days <= 90
            and 0.55 <= q.delta <= 0.75
        ),
        key=lambda q: (round(abs(q.delta - 0.65), 12), spread(q), q.id),
        default=None,
    )


def trigger(p, b):
    if b.o <= p.stop:
        return "open", b.o, "gap"
    if p.pending:
        return "open", b.o, "close_signal"
    if p.target and b.o >= p.target:
        return "open", b.o, "target_gap"
    if b.l <= p.stop:
        return "stop", p.stop, "stop"
    if p.target and b.h >= p.target:
        return "target", p.target, "target"
    return None


def trail(p, b, rule):
    p.high = max(p.high, b.c)
    if rule == "atr":
        p.stop = max(p.stop, p.high - 3 * b.atr)
    if rule == "low":
        p.stop = max(p.stop, b.low)
    p.pending = (rule == "ema" and b.c < b.ema) or (rule == "sma" and b.c < b.sma)


def replay(days, bars, quotes, events, arm, bps, selected):
    cash = 100000.0
    positions = {}
    trades = []
    errors = []
    skip = Counter()
    curve = []
    exposures = []
    rule = arm.split("_")[-1]
    random_arm = arm.startswith("random")
    slip = bps / 10000

    def equity():
        return cash + sum(p.mark * p.units for p in positions.values())

    def freeze(p, why):
        p.frozen = True
        errors.append([d, p.id, why])

    def sell(p, event, price, why):
        nonlocal cash
        if CALL:
            if event in ("stop", "target"):
                event = f"{event}/{arm}/{p.id}"
            q = quotes.get((d, p.s, event), {}).get(p.contract)
            if not valid(q) or q.bs < p.n:
                freeze(p, "missing executable " + event)
                return
            price = q.bid
        proceeds = price * (1 - slip) * p.units - p.fee
        cash += proceeds
        pnl = proceeds - p.cost
        trades.append(
            dict(
                id=p.id,
                entry=p.day,
                exit=d,
                reason=why,
                contract=p.contract,
                quantity=p.n,
                cost=p.cost,
                proceeds=proceeds,
                pnl=pnl,
                R=pnl / p.risk,
                net_return=pnl / p.cost,
            )
        )
        del positions[p.s]

    for d in days:
        today = bars[d]
        for s, p in list(positions.items()):
            if p.frozen:
                continue
            if s not in today:
                freeze(p, "membership ended")
                continue
            b = today[s]
            if CALL and (p.expiry - date.fromisoformat(d)).days <= 7:
                sell(p, "open", b.o, "expiry")
                continue
            hit = trigger(p, b)
            if hit and hit[0] == "open":
                sell(p, *hit)
                continue
            if not CALL:
                p.mark = b.o
            else:
                q = quotes.get((d, s, "open"), {}).get(p.contract)
                if valid(q):
                    p.mark = q.bid
                else:
                    errors.append([d, p.id, "missing open mark"])
        for e in events.get(d, []):
            if e.bounce == random_arm or (random_arm and e.id not in selected):
                continue
            s = e.s
            if s not in today:
                skip["missing_next_open"] += 1
                continue
            if s in positions or len(positions) >= 10:
                skip["capacity"] += 1
                continue
            fill = today[s].o * (1 if CALL else 1 + slip)
            risk = fill - e.stop
            if not 0.01 - 1e-12 <= risk / fill <= 0.04 + 1e-12:
                skip["risk"] += 1
                continue
            budget = equity() * 0.005
            if CALL:
                book = quotes.get((d, s, "open"), {})
                q = choose(book, d)
                if not q:
                    if not book:
                        errors.append([d, e.id, "missing chain"])
                    skip["no_contract"] += 1
                    continue
                unit = q.ask * (1 + slip) * 100 + 0.65
                n = min(q.az, int(min(cash, budget) // unit))
                cost = n * unit
                fee = n * 0.65
            else:
                fee = float(bps > 0)
                n = int(
                    min(
                        (cash - fee) // fill,
                        (budget - 2 * fee) // (risk + e.stop * slip),
                    )
                )
                cost = n * fill + fee
            if n < 1:
                skip["budget"] += 1
                continue
            cash -= cost
            positions[s] = Obj(
                id=e.id,
                s=s,
                day=d,
                n=n,
                units=n * (100 if CALL else 1),
                fee=fee,
                cost=cost,
                risk=cost if CALL else risk * n,
                mark=q.bid if CALL else fill,
                contract=q.id if CALL else None,
                expiry=q.expiry if CALL else None,
                stop=e.stop,
                target=(
                    fill + {"two": 2, "three": 3}[rule] * risk
                    if rule in ("two", "three")
                    else None
                ),
                pending=False,
                frozen=False,
                high=0,
            )
        exposures.append(1 - cash / equity() if equity() > 0 else 0)
        for s, p in list(positions.items()):
            if p.frozen:
                continue
            b = today[s]
            hit = trigger(p, b)
            if hit:
                sell(p, *hit)
                continue
            trail(p, b, rule)
            if CALL:
                q = quotes.get((d, s, "close"), {}).get(p.contract)
                if valid(q):
                    p.mark = q.bid
                else:
                    errors.append([d, p.id, "missing close mark"])
            else:
                p.mark = b.c
        curve.append(equity())
    return summary(trades, curve, exposures, errors, skip, positions)


def summary(trades, curve, exp, errors, skip, positions):
    pnl = [t["pnl"] for t in trades]
    wins = [x for x in pnl if x > 0]
    loss = [x for x in pnl if x < 0]
    streak = worst = 0
    for x in pnl:
        streak = streak + 1 if x < 0 else 0
        worst = max(worst, streak)
    peak = last = 100000
    dd = 0
    returns = []
    for x in curve:
        peak = max(x, peak)
        dd = max(dd, 1 - x / peak)
        returns.append(x / last - 1 if last else 0)
        last = x
    sd = pstdev(returns) if returns else 0
    return dict(
        count=len(pnl),
        net_R=sum(t["R"] for t in trades),
        net_pnl=sum(pnl),
        avg_win=mean(wins) if wins else None,
        avg_loss=mean(loss) if loss else None,
        PF=-sum(wins) / sum(loss) if loss else None,
        CAGR=(
            (last / 100000) ** (252 / len(curve)) - 1
            if len(curve) >= 20 and last > 0
            else None
        ),
        drawdown=dd,
        exposure=mean(exp) if exp else None,
        Sharpe=mean(returns) * math.sqrt(252) / sd if sd else None,
        losing_streak=worst,
        missing=errors,
        abstentions=skip,
        unresolved=[p.id for p in positions.values()],
        trades=trades,
        equity=curve,
    )


def bootstrap(days, values):
    import numpy as np

    n = len(days)
    a = np.array(
        [[sum(values.get(d, [])), len(values.get(d, []))] for d in days], dtype=float
    )
    total, count = a.sum(axis=0)
    if not count:
        return dict(pairs=0)
    estimate = total / count
    rng = np.random.default_rng(SEED)
    prefix = np.vstack(([0, 0], np.cumsum(a[np.arange(n + 20) % n], axis=0)))
    blocks = prefix[20 : 20 + n] - prefix[:n]
    samples = []
    for _ in range(100):
        draws = blocks[rng.integers(n, size=(100, n // 20))].sum(axis=1)
        i = rng.integers(n, size=100)
        draws += prefix[i + n % 20] - prefix[i]
        samples.extend(x / y for x, y in draws if y)
    if len(samples) < 9500:
        return dict(pairs=int(count), mean_R=estimate, valid=len(samples))
    p = (1 + int(np.sum(np.abs(np.array(samples) - estimate) >= abs(estimate)))) / (
        1 + len(samples)
    )
    lo, hi = np.quantile(samples, [0.025 / 24, 1 - 0.025 / 24])
    return dict(
        pairs=int(count),
        mean_R=estimate,
        valid=len(samples),
        lower=lo,
        upper=hi,
        p=p,
        p_adj=min(1, 24 * p),
    )


def compare(days, arms, matches, confirm):
    indexes = {k: {t["id"]: t for t in v["trades"]} for k, v in arms.items()}
    out = {}

    def contrast(name, *keys):
        values = defaultdict(list)
        for key, control in matches.items():
            ts = [
                indexes[k].get(control if k.startswith("random") else key) for k in keys
            ]
            if all(ts):
                values[ts[0]["entry"]].append(
                    sum(t["R"] * sign for t, sign in zip(ts, [1, -1, -1, 1]))
                )
        r = bootstrap(days, values)
        if r["pairs"] < 30:
            r["status"] = "underpowered"
        elif any(arms[k]["missing"] or arms[k]["unresolved"] for k in keys):
            r["status"] = "incomplete"
        elif not confirm:
            r["status"] = "descriptive"
        elif (
            arms[keys[0]]["net_pnl"] > 0
            and r.get("lower", 0) > 0
            and r.get("p_adj", 1) < 0.05
        ):
            r["status"] = "supported"
        else:
            r["status"] = "unsupported"
        out[name] = r

    for k in ("sma", "atr"):
        contrast("entry_" + k, k, "random_" + k)
    for k in ("ema", "two", "atr", "low", "three"):
        contrast("exit_" + k, "sma", k)
    contrast("interaction", "sma", "random_sma", "atr", "random_atr")
    return out


def run(directory):
    require(
        digest((ROOT / "momentum_registration.json").read_text(encoding="utf-8").encode())
        == "cf9de90c288f88112d861db59adde22b34149dbc7985f946b3810373b8f0f1cc",
        "registration drift",
    )
    require(
        # Preserve the original Windows registration digest on every platform.
        digest((ROOT / "MOMENTUM_PULLBACK_SPEC.md").read_text(encoding="cp1252").encode())
        == REG["protocol_sha256"],
        "protocol drift",
    )
    days, bars, quotes, m = acquire(directory)
    events = prepare(days, bars)
    report = dict(
        registration=REG,
        manifest=m,
        code=digest(Path(__file__).read_text(encoding="utf-8").encode()),
        promotion=False,
        splits={},
    )
    for name, (start, end) in SPLITS.items():
        ds = [d for d in days if start <= d <= end]
        if not ds:
            report["splits"][name] = {"status": "no coverage"}
            continue
        ev = {d: [e for e in events.get(d, []) if e.id[:10] >= start] for d in ds}
        matches = match(ev, ds)
        part = dict(
            days=ds,
            matches=matches,
            unmatched=list(matches.values()).count(None),
            costs={},
        )
        report["splits"][name] = part
        for cost in (0, 5, 10):
            selected = set(matches.values())
            arms = {
                k: replay(ds, bars, quotes, ev, k, cost, selected) for k in REG["arms"]
            }
            part["costs"][cost] = dict(
                arms=arms,
                contrasts=compare(ds, arms, matches, name == "holdout" and cost > 0),
            )
    return report


def dashboard(report):
    page = [
        "<!doctype html><meta charset=utf-8><title>Momentum research</title><style>body{font:15px system-ui;margin:3%;color:#143047}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ccc;text-align:right}th{background:#def}</style>",
        "<h1>Momentum · "
        + REG["instrument"]
        + "</h1>Offline research only. No promotion. P&L is realized. Equity uses closing marks. Missing marks make estimates provisional.",
    ]

    def table(rows, cols):
        page.append("<table><tr><th>" + "</th><th>".join(cols.split()) + "</th></tr>")
        for k, r in rows.items():
            page.append("<tr><td>" + k + "</td>")
            for c in cols.split()[1:]:
                x = r.get(c)
                if isinstance(x, list):
                    x = len(x)
                page.append(
                    "<td>"
                    + (
                        f"{x:.5g}"
                        if isinstance(x, float)
                        else html.escape(str(x if x is not None else "—"))
                    )
                    + "</td>"
                )
            page.append("</tr>")
        page.append("</table>")

    for name, part in report["splits"].items():
        page.append("<h2>" + name + "</h2>")
        if "status" in part:
            page.append(part["status"])
            continue
        page.append(
            f'{part["days"][0]} to {part["days"][-1]} · {part["unmatched"]} unmatched'
        )
        for cost, row in part["costs"].items():
            page.append(f"<h3>{cost} bps per side</h3>")
            table(
                row["arms"],
                "arm count net_R net_pnl avg_win avg_loss PF CAGR drawdown exposure Sharpe losing_streak missing unresolved",
            )
            table(row["contrasts"], "contrast pairs mean_R lower upper p p_adj status")
    return "".join(page)


def fetch(base, destination, manifest_sha):
    """Download a pinned export from a credential-free HTTPS endpoint."""
    from urllib.parse import urlsplit
    from urllib.request import urlopen
    from tempfile import TemporaryDirectory
    from shutil import copytree

    url = urlsplit(base)
    require(
        url.scheme == "https"
        and url.hostname
        and not (url.username or url.query or url.fragment),
        "expected HTTPS export directory",
    )
    with TemporaryDirectory() as tmp:
        for name in ["manifest.json", "sessions.csv", "membership.csv", "bars.csv"] + (
            ["quotes.csv"] if CALL else []
        ):
            with urlopen(base.rstrip("/") + "/" + name, timeout=60) as response:
                require(
                    urlsplit(response.geturl()).scheme == "https", "insecure redirect"
                )
                data = response.read()
            if name == "manifest.json":
                require(digest(data) == manifest_sha, "manifest checksum")
            (Path(tmp) / name).write_bytes(data)
        acquire(tmp)
        copytree(tmp, destination)


if __name__ == "__main__":
    if sys.argv[1:2] == ["fetch"]:
        fetch(*sys.argv[2:])
        sys.exit(0)
    source, dest = sys.argv[1:]
    from research_experiments import ExperimentRegistry

    out = Path(dest)
    out.mkdir(parents=True, exist_ok=False)
    registry = ExperimentRegistry(str(out / "experiments.sqlite"))
    try:
        for arm in REG["arms"]:
            registry.register(
                name=REG["id"] + "/" + arm,
                hypothesis=REG["plan"],
                component="momentum",
                baseline={"arm": "sma"},
                candidate={"arm": arm},
                dataset_id=digest((Path(source) / "manifest.json").read_bytes()),
                eval_window=("2000-01-01", "2026-03-13"),
                rejection_criteria={
                    "minimum_pairs": 30,
                    "corrected_lower_bound": 0,
                    "missing_exits": 0,
                },
            )
    finally:
        registry.close()
    result = run(source)
    (out / "report.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False), encoding="utf8"
    )
    (out / "index.html").write_text(dashboard(result), encoding="utf8")
