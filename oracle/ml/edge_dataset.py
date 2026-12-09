"""Point-in-time tournament dataset exporter (P0-1).

Joins the Oracle feature store (sqlite ``features`` table) with captured
quote ticks (one JSONL file per OCC symbol) to produce three artifacts:

- ``inference.jsonl``: per-decision identifiers and features only. No
  outcome or post-decision fields appear here; it is the only file that
  may be exposed to model inference.
- ``outcomes.jsonl``: entry and exit quotes selected by an immutable
  declared exit policy (time exit at a fixed horizon after the entry
  quote event). Joined to predictions only after predictions are frozen.
- ``manifest.json``: SHA-256 fingerprints of every input and output,
  export git SHA, row counts, mutually exclusive rejection accounting,
  quote provenance breakdown, and the session calendar.

Quotes are indicative captures (per-tick provenance is recorded); they are
a quote proxy, not evidence of executable fills. The entry quote is the
first tick observed at or after decision time plus a declared order-arrival
latency; the exit quote is the first tick at or after the entry quote event
plus the declared horizon. All timestamps are timezone-aware UTC.

Tick ``ts`` is the feed's quote event time while ``captured_at_utc`` is the
local capture clock; the two clocks can disagree by a few seconds. Within a
declared ``clock_skew_tolerance_s`` the availability time is conservatively
clamped to ``max(ts, captured_at_utc)`` (never earlier than the event);
skew beyond the tolerance is treated as corruption and aborts the export.

The exporter fails closed. Structural inconsistencies (duplicate decision
IDs, corrupt tick files, ambiguous symbol joins, unparseable feature rows)
abort the entire export. Per-candidate data problems reject that candidate
with exactly one reason, counted in the manifest; nothing is silently
substituted and no synthetic outcomes are produced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timedelta, timezone

from pricing_diagnostics import classify_quote, QUOTE_OK
from oracle.ml.registry import current_git_sha
from oracle.ml.valuation import parse_occ_symbol

SCHEMA_VERSION = "edge_dataset.v1"
DEFAULT_KINDS = ("candidate", "shadow_candidate")

_TICK_FIELDS = ("ts", "bid", "ask", "quote_age_s", "provenance", "symbol", "captured_at_utc")


class StructuralError(ValueError):
    """Input corruption that invalidates the whole export."""


def _parse_utc(value, field):
    """Strict tz-aware ISO-8601 parse, normalised to UTC."""
    if not isinstance(value, str):
        raise ValueError(f"{field}: not a string")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"{field}: naive timestamp")
    return dt.astimezone(timezone.utc)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ticks(path, clock_skew_tolerance_s):
    """Parse one tick file; any malformed line is structural (fail closed)."""
    expected_symbol = os.path.basename(path)[: -len(".jsonl")]
    ticks = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                for field in _TICK_FIELDS:
                    if field not in row:
                        raise ValueError(f"missing field {field}")
                if row["symbol"] != expected_symbol:
                    raise ValueError(
                        f"ambiguous join: tick symbol {row['symbol']!r} in file for {expected_symbol!r}"
                    )
                event_at = _parse_utc(row["ts"], "ts")
                available_at = _parse_utc(row["captured_at_utc"], "captured_at_utc")
                if available_at < event_at:
                    skew = (event_at - available_at).total_seconds()
                    if skew > clock_skew_tolerance_s:
                        raise ValueError(
                            f"captured_at_utc precedes ts by {skew:.3f}s (> tolerance)"
                        )
                    # Cross-clock skew: never claim availability before the event.
                    available_at = event_at
                bid, ask = float(row["bid"]), float(row["ask"])
                age = row["quote_age_s"]
                age = None if age is None else float(age)
                if age is not None and (not math.isfinite(age) or age < 0):
                    raise ValueError("invalid quote_age_s")
                provenance = row["provenance"]
                if not isinstance(provenance, str) or not provenance:
                    raise ValueError("missing provenance")
            except (ValueError, TypeError, KeyError) as exc:
                raise StructuralError(f"{path}:{lineno}: {exc}") from exc
            ticks.append(
                {
                    "event_at": event_at,
                    "available_at": available_at,
                    "bid": bid,
                    "ask": ask,
                    "quote_age_s": age,
                    "provenance": provenance,
                }
            )
    ticks.sort(key=lambda t: t["event_at"])
    return ticks


def _first_tick_in(ticks, not_before, deadline):
    for tick in ticks:
        if tick["event_at"] >= not_before:
            return tick if tick["event_at"] <= deadline else None
    return None


def _quote_record(tick, max_quote_age_s):
    classification = classify_quote(
        tick["bid"], tick["ask"], quote_age_s=tick["quote_age_s"], max_age_s=max_quote_age_s
    )
    record = {
        "event_at": tick["event_at"].isoformat(),
        "available_at": tick["available_at"].isoformat(),
        "bid": tick["bid"],
        "ask": tick["ask"],
        "quote_age_s": tick["quote_age_s"],
        "provenance": tick["provenance"],
        "classification": classification,
    }
    return record, classification


def export_dataset(
    dataset_path,
    ticks_dir,
    out_dir,
    underlying,
    sessions=None,
    kinds=DEFAULT_KINDS,
    horizon_minutes=60.0,
    latency_s=2.0,
    max_entry_wait_s=180.0,
    max_exit_wait_s=900.0,
    max_quote_age_s=120.0,
    clock_skew_tolerance_s=10.0,
):
    params = {
        "horizon_minutes": horizon_minutes,
        "latency_s": latency_s,
        "max_entry_wait_s": max_entry_wait_s,
        "max_exit_wait_s": max_exit_wait_s,
        "max_quote_age_s": max_quote_age_s,
        "clock_skew_tolerance_s": clock_skew_tolerance_s,
    }
    for name, value in params.items():
        if not (isinstance(value, (int, float)) and math.isfinite(value)):
            raise ValueError(f"{name}: not finite")
        if value < 0 or (value == 0 and name not in ("latency_s", "clock_skew_tolerance_s")):
            raise ValueError(f"{name}: must be positive")
    if not underlying or not isinstance(underlying, str):
        raise ValueError("underlying required")
    kinds = tuple(kinds)
    if not kinds:
        raise ValueError("kinds required")

    query = (
        "SELECT decision_id, symbol, underlying, session, as_of, kind, features_json "
        "FROM features WHERE underlying = ? AND kind IN (%s)" % ",".join("?" * len(kinds))
    )
    args = [underlying, *kinds]
    if sessions:
        sessions = sorted(set(sessions))
        query += " AND session IN (%s)" % ",".join("?" * len(sessions))
        args += sessions
    query += " ORDER BY as_of, decision_id"

    con = sqlite3.connect(f"file:{dataset_path}?mode=ro", uri=True)
    try:
        rows = con.execute(query, args).fetchall()
    finally:
        con.close()

    exit_policy = {
        "type": "time_exit",
        "horizon_minutes": horizon_minutes,
        "latency_s": latency_s,
        "max_entry_wait_s": max_entry_wait_s,
        "max_exit_wait_s": max_exit_wait_s,
    }

    tick_cache = {}
    tick_hashes = {}
    seen = set()
    rejected = {}
    provenance_counts = {}
    accepted_sessions = {}
    inference_rows = []
    outcome_rows = []

    def reject(reason):
        rejected[reason] = rejected.get(reason, 0) + 1

    for decision_id, symbol, row_underlying, session, as_of, kind, features_json in rows:
        if decision_id in seen:
            raise StructuralError(f"duplicate decision_id {decision_id}")
        seen.add(decision_id)
        try:
            features = json.loads(features_json)
            if not isinstance(features, dict):
                raise ValueError("features_json is not an object")
        except (ValueError, TypeError) as exc:
            raise StructuralError(f"{decision_id}: bad features_json: {exc}") from exc

        try:
            decision_at = _parse_utc(as_of, "as_of")
        except ValueError:
            reject("invalid_decision_ts")
            continue
        contract = parse_occ_symbol(symbol)
        if contract is None:
            reject("unparseable_symbol")
            continue
        if contract["underlying"] != row_underlying:
            reject("underlying_mismatch")
            continue
        if decision_at.date().isoformat() != session:
            reject("session_mismatch")
            continue

        if symbol not in tick_cache:
            path = os.path.join(ticks_dir, f"{symbol}.jsonl")
            if os.path.exists(path):
                tick_cache[symbol] = _load_ticks(path, clock_skew_tolerance_s)
                tick_hashes[symbol] = _sha256_file(path)
            else:
                tick_cache[symbol] = None
        ticks = tick_cache[symbol]
        if ticks is None:
            reject("no_tick_file")
            continue

        entry_from = decision_at + timedelta(seconds=latency_s)
        entry = _first_tick_in(ticks, entry_from, entry_from + timedelta(seconds=max_entry_wait_s))
        if entry is None:
            reject("no_timely_entry_quote")
            continue
        entry_record, entry_class = _quote_record(entry, max_quote_age_s)
        if entry_class != QUOTE_OK:
            reject(f"entry_quote_{entry_class}")
            continue

        exit_from = entry["event_at"] + timedelta(minutes=horizon_minutes)
        exit_tick = _first_tick_in(ticks, exit_from, exit_from + timedelta(seconds=max_exit_wait_s))
        if exit_tick is None:
            reject("no_exit_quote")
            continue
        exit_record, exit_class = _quote_record(exit_tick, max_quote_age_s)
        if exit_class != QUOTE_OK:
            reject(f"exit_quote_{exit_class}")
            continue
        if exit_tick["event_at"] <= entry["event_at"]:
            reject("exit_not_after_entry")
            continue

        inference_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "decision_id": decision_id,
                "candidate_id": decision_id,  # alias; one decision per candidate
                "session": session,
                "kind": kind,
                "underlying": row_underlying,
                "symbol": symbol,
                "contract": {
                    "underlying": contract["underlying"],
                    "expiration": contract["expiration"],
                    "option_type": contract["option_type"],
                    "strike": contract["strike"],
                },
                "decision_at": decision_at.isoformat(),
                "feature_event_at": decision_at.isoformat(),
                "feature_available_at": decision_at.isoformat(),
                "features": features,
            }
        )
        outcome_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "decision_id": decision_id,
                "symbol": symbol,
                "session": session,
                "exit_policy": exit_policy,
                "entry": entry_record,
                "exit": exit_record,
                "provenance": "quote_proxy_indicative",
            }
        )
        for rec in (entry_record, exit_record):
            provenance_counts[rec["provenance"]] = provenance_counts.get(rec["provenance"], 0) + 1
        accepted_sessions[session] = accepted_sessions.get(session, 0) + 1

    accepted = len(inference_rows)
    scanned = len(seen)
    if scanned != accepted + sum(rejected.values()):
        raise StructuralError("accounting identity violated")

    os.makedirs(out_dir, exist_ok=True)
    outputs = {}
    for name, payload in (("inference", inference_rows), ("outcomes", outcome_rows)):
        path = os.path.join(out_dir, f"{name}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for row in payload:
                json.dump(row, f, allow_nan=False, sort_keys=True)
                f.write("\n")
        outputs[name] = {"path": path, "rows": len(payload), "sha256": _sha256_file(path)}

    session_calendar = sorted(accepted_sessions)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config": {
            "underlying": underlying,
            "kinds": list(kinds),
            "sessions_filter": sessions or None,
            "exit_policy": exit_policy,
            "max_quote_age_s": max_quote_age_s,
            "clock_skew_tolerance_s": clock_skew_tolerance_s,
        },
        "inputs": {
            "dataset_sqlite": {"path": str(dataset_path), "sha256": _sha256_file(dataset_path)},
            "tick_files": dict(sorted(tick_hashes.items())),
        },
        "export": {
            "git_sha": current_git_sha(),
            "exported_at": datetime.now(timezone.utc).isoformat(),
        },
        "counts": {
            "scanned": scanned,
            "accepted": accepted,
            "rejected": dict(sorted(rejected.items())),
        },
        "quote_provenance_breakdown": dict(sorted(provenance_counts.items())),
        "sessions": {s: accepted_sessions[s] for s in session_calendar},
        "date_range": [session_calendar[0], session_calendar[-1]] if session_calendar else None,
        "outputs": outputs,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, allow_nan=False, sort_keys=True)
        f.write("\n")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("--ticks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--underlying", required=True)
    p.add_argument("--sessions", nargs="*", default=None)
    p.add_argument("--kinds", nargs="*", default=list(DEFAULT_KINDS))
    p.add_argument("--horizon-minutes", type=float, default=60.0)
    p.add_argument("--latency-s", type=float, default=2.0)
    p.add_argument("--max-entry-wait-s", type=float, default=180.0)
    p.add_argument("--max-exit-wait-s", type=float, default=900.0)
    p.add_argument("--max-quote-age-s", type=float, default=120.0)
    p.add_argument("--clock-skew-tolerance-s", type=float, default=10.0)
    args = p.parse_args()
    manifest = export_dataset(
        args.dataset,
        args.ticks,
        args.out,
        args.underlying,
        sessions=args.sessions,
        kinds=tuple(args.kinds),
        horizon_minutes=args.horizon_minutes,
        latency_s=args.latency_s,
        max_entry_wait_s=args.max_entry_wait_s,
        max_exit_wait_s=args.max_exit_wait_s,
        max_quote_age_s=args.max_quote_age_s,
        clock_skew_tolerance_s=args.clock_skew_tolerance_s,
    )
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
