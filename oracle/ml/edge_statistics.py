"""P0-5 statistical validation for the frozen edge tournament.

Paired session-block bootstrap of each challenger arm against the frozen
control, plus absolute profitability intervals for every arm, across all
three preregistered friction multipliers.  The comparison family is fixed
by the frozen protocol (15 paired + 18 absolute = 33) and every interval
is Bonferroni-corrected across the FULL family — not per block.

Method
------
* The unit of resampling is the trading session.  Zero-trade sessions
  contribute 0.0 and are always included (``include_zero_trade_sessions``).
* One resample-index matrix is drawn from the protocol seed and shared by
  every comparison, so all intervals are computed on identical session
  resamples (pairing is preserved across arms and frictions) and the run
  is deterministic.
* Paired statistic: mean daily (challenger - control) P&L.  Absolute
  statistic: mean daily arm P&L.  Percentile intervals use the sorted
  empirical draws with tail = alpha / (2 * total_comparisons).
* Fewer than 2 sessions -> status ``insufficient_sessions`` with no
  interval, per the protocol's insufficient-data rule.

Everything cross-checks the frozen protocol before and after computing:
family sizes, challenger list, friction set, n_boot, seed and alpha all
come from the protocol and any divergence fails closed.  Nothing here
changes thresholds or re-weights arms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from oracle.ml import registry as reg
from oracle.ml.edge_protocol import ProtocolError, verify_protocol

SCHEMA_VERSION = "edge_statistics.v1"
CONTROL_ARM = "control"


class StatisticsError(Exception):
    """Statistical-validation integrity failure; fail closed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x)


def session_vector(daily_pnl: Dict[str, Any], sessions: Sequence[str],
                   label: str) -> np.ndarray:
    """Per-session P&L vector in protocol session order.

    Every protocol session must be present (zero-trade sessions carry an
    explicit 0.0 from the tournament) and finite; extras or gaps fail
    closed because they would silently change the resampling population.
    """
    if set(daily_pnl) != set(sessions):
        raise StatisticsError(
            f"{label}: daily_pnl sessions diverge from the protocol "
            f"session list: {sorted(set(daily_pnl) ^ set(sessions))}")
    out = []
    for s in sessions:
        v = daily_pnl[s]
        if not _finite(v):
            raise StatisticsError(f"{label}: non-finite daily pnl "
                                  f"{v!r} for session {s}")
        out.append(float(v))
    return np.asarray(out, dtype=float)


def bootstrap_ci(values: np.ndarray, idx: np.ndarray,
                 tail: float) -> Tuple[float, float, float]:
    """(point mean, lo, hi) percentile interval from shared indices."""
    draws = np.sort(values[idx].mean(axis=1))
    n = draws.shape[0]
    lo = draws[int(math.floor(tail * (n - 1)))]
    hi = draws[int(math.ceil((1.0 - tail) * (n - 1)))]
    return float(values.mean()), float(lo), float(hi)


def _stats_block(protocol: Dict[str, Any]) -> Dict[str, Any]:
    st = protocol.get("statistics")
    if not isinstance(st, dict):
        raise StatisticsError("protocol lacks a statistics block")
    for key in ("alpha", "n_boot", "seed", "challengers", "family",
                "method", "insufficient_data_rule",
                "include_zero_trade_sessions"):
        if key not in st:
            raise StatisticsError(f"protocol statistics lacks {key!r}")
    if st["method"] != "paired_session_block_bootstrap_vs_control":
        raise StatisticsError(f"unsupported method {st['method']!r}")
    if not st["include_zero_trade_sessions"]:
        raise StatisticsError("zero-trade sessions must be included")
    if int(st["n_boot"]) < 20000:
        raise StatisticsError(f"n_boot {st['n_boot']} < 20000 minimum")
    if not (0.0 < float(st["alpha"]) < 1.0):
        raise StatisticsError(f"invalid alpha {st['alpha']!r}")
    return st


def compute_statistics(results: Dict[str, Any],
                       protocol: Dict[str, Any]) -> Dict[str, Any]:
    """All 33 preregistered intervals from the tournament results doc."""
    st = _stats_block(protocol)
    res = results["results"]
    sessions: List[str] = list(res["sessions"])
    fkeys: List[str] = list(res["frictions"])
    arms: Dict[str, Any] = res["arms"]

    challengers = list(st["challengers"])
    if CONTROL_ARM not in arms:
        raise StatisticsError("tournament results lack the control arm")
    if set(arms) != {CONTROL_ARM, *challengers}:
        raise StatisticsError(
            "tournament arms diverge from protocol challengers: "
            f"{sorted(set(arms) ^ {CONTROL_ARM, *challengers})}")

    family = st["family"]
    n_paired = len(challengers) * len(fkeys)
    n_abs = (len(challengers) + 1) * len(fkeys)
    total = n_paired + n_abs
    if (family.get("paired_intervals") != n_paired
            or family.get("absolute_intervals") != n_abs
            or family.get("total_comparisons") != total):
        raise StatisticsError(
            f"comparison family mismatch: computed paired={n_paired} "
            f"absolute={n_abs} total={total}, frozen {family!r}")
    if family.get("correction") != "bonferroni":
        raise StatisticsError(
            f"unsupported correction {family.get('correction')!r}")

    alpha = float(st["alpha"])
    n_boot = int(st["n_boot"])
    seed = int(st["seed"])
    tail = alpha / (2.0 * total)

    n_sessions = len(sessions)
    insufficient = n_sessions < 2
    idx = None
    if not insufficient:
        rng = np.random.default_rng(seed)
        # one shared resample matrix: identical session draws for every
        # interval keep the comparisons paired and the run deterministic
        idx = rng.integers(0, n_sessions, size=(n_boot, n_sessions))

    vectors: Dict[str, Dict[str, np.ndarray]] = {}
    for arm in (CONTROL_ARM, *challengers):
        vectors[arm] = {}
        for fk in fkeys:
            block = arms[arm].get(fk)
            if block is None:
                raise StatisticsError(f"{arm} lacks friction {fk}")
            vectors[arm][fk] = session_vector(
                block["daily_pnl"], sessions, f"{arm}/{fk}")

    def interval(kind: str, arm: str, fk: str,
                 values: np.ndarray) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "kind": kind, "arm": arm, "friction": fk,
            "sessions": n_sessions, "n_boot": n_boot,
            "familywise_alpha": alpha, "comparisons": total,
            "per_interval_tail": tail,
        }
        if insufficient:
            rec.update({"status": "insufficient_sessions",
                        "mean_daily": None, "ci": None,
                        "positive_lower_bound": None})
            return rec
        mean, lo, hi = bootstrap_ci(values, idx, tail)
        rec.update({"status": "estimated", "mean_daily": mean,
                    "ci": [lo, hi], "positive_lower_bound": bool(lo > 0.0)})
        return rec

    paired: List[Dict[str, Any]] = []
    absolute: List[Dict[str, Any]] = []
    for fk in fkeys:
        for arm in (CONTROL_ARM, *challengers):
            absolute.append(interval("absolute", arm, fk, vectors[arm][fk]))
        for arm in challengers:
            paired.append(interval(
                "paired_vs_control", arm, fk,
                vectors[arm][fk] - vectors[CONTROL_ARM][fk]))

    assert len(paired) == n_paired and len(absolute) == n_abs

    supported = [f"{r['arm']}@{r['friction']}" for r in paired
                 if r.get("positive_lower_bound")]
    abs_positive = [f"{r['arm']}@{r['friction']}" for r in absolute
                    if r.get("positive_lower_bound")]
    return {
        "method": st["method"],
        "correction": "bonferroni",
        "family": {"paired_intervals": n_paired,
                   "absolute_intervals": n_abs,
                   "total_comparisons": total},
        "alpha": alpha, "per_interval_tail": tail,
        "n_boot": n_boot, "seed": seed,
        "sessions": sessions,
        "insufficient_data": insufficient,
        "insufficient_data_rule": st["insufficient_data_rule"],
        "paired": paired,
        "absolute": absolute,
        "summary": {
            "paired_improvements_supported": supported,
            "absolute_positive_lower_bounds": abs_positive,
        },
    }


def run_statistics(tournament_path: str, protocol_path: str,
                   out_dir: str) -> Dict[str, Any]:
    """Integrity-checked statistics run; writes ``statistics.json``."""
    pre = verify_protocol(protocol_path)
    protocol = _load_json(protocol_path)
    results = _load_json(tournament_path)
    pinned = (results.get("protocol") or {}).get("sha256")
    if pinned != pre["protocol_sha256"]:
        raise StatisticsError(
            f"tournament results pin protocol {pinned!r} but the live "
            f"protocol hashes to {pre['protocol_sha256']!r}")
    tournament_sha = reg.sha256_file(tournament_path)

    stats = compute_statistics(results, protocol)

    post = verify_protocol(protocol_path)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "git_sha": reg.current_git_sha(),
        "protocol": {"path": protocol_path,
                     "sha256": pre["protocol_sha256"]},
        "tournament_results": {"path": tournament_path,
                               "sha256": tournament_sha},
        "verification": {"pre": pre, "post": post},
        "statistics": stats,
        "promotion_eligible": False,
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "statistics.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    doc["output"] = out_path
    return doc


def _load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise StatisticsError(f"unreadable JSON {path!r}: {e}") from e


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tournament", required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    try:
        doc = run_statistics(args.tournament, args.protocol, args.out_dir)
    except (ProtocolError, StatisticsError) as e:
        print(json.dumps({"status": "failed", "error": str(e)}, indent=2))
        return 1
    st = doc["statistics"]
    print(json.dumps({
        "status": "ok",
        "insufficient_data": st["insufficient_data"],
        "summary": st["summary"],
        "output": doc["output"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
