"""Promotion-gate evaluation for the frozen edge tournament (no promotion).

Mechanically evaluates every preregistered gate from the frozen protocol's
``promotion_gates`` block against the integrity-pinned tournament results
and statistics artifacts, per challenger arm.  Follows the repository's
promotion conventions (oracle/ml/promotion.py, promotion402.py):

* there is NO promote output and NO code path that changes the registry,
  a flag, or any trading behavior — the best possible verdict is
  ``eligible_pending_human_review``;
* absent or thin evidence => ``insufficient_evidence`` (thresholds are
  never relaxed); adequate evidence with any failed gate =>
  ``do_not_promote``;
* gate thresholds come verbatim from the frozen protocol and are embedded
  in the emitted report for auditability — nothing here defines or tunes
  a threshold;
* the protocol freezes ``enabled: false`` for these gates: evaluation is
  informational and auto-promotion is structurally refused (an enabled
  gate block is rejected, fail closed).

Gate semantics (base friction "1.0" unless the gate names its own):

* ``oos_expectancy_positive``   — per-trade expectancy at 1.0x > 0
* ``absolute_ci_lower_positive``— Bonferroni absolute CI lower at 1.0x > 0
* ``paired_ci_vs_control_lower_positive`` — paired-vs-control CI lower
  at 1.0x > 0
* ``profit_factor_min``         — profit factor at 1.0x >= threshold
* ``positive_at_friction``      — net P&L > 0 at the named multiplier
* ``min_completed_trades``      — completed trades at 1.0x >= threshold
* ``min_forward_paper_sessions``— forward paper sessions >= threshold;
  this historical replay provides NONE, so the gate reads 0 from an
  explicit ``forward_paper_sessions`` input (default 0) and the evidence
  source is recorded.

Integrity: the statistics artifact must pin the live protocol hash and
the exact tournament-results file supplied; the protocol is verified
before and after.  Any divergence fails closed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from oracle.ml import registry as reg
from oracle.ml.edge_protocol import ProtocolError, verify_protocol

SCHEMA_VERSION = "edge_promotion.v1"
CONTROL_ARM = "control"
BASE_FRICTION = "1.0"

GATE_KEYS = (
    "enabled", "oos_expectancy_positive", "absolute_ci_lower_positive",
    "paired_ci_vs_control_lower_positive", "profit_factor_min",
    "positive_at_friction", "min_completed_trades",
    "min_forward_paper_sessions",
)

VERDICTS = ("eligible_pending_human_review", "do_not_promote",
            "insufficient_evidence")


class PromotionError(Exception):
    """Promotion-evaluation integrity failure; fail closed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise PromotionError(f"unreadable JSON {path!r}: {e}") from e


def _gates_block(protocol: Dict[str, Any]) -> Dict[str, Any]:
    gates = protocol.get("promotion_gates")
    if not isinstance(gates, dict):
        raise PromotionError("protocol lacks a promotion_gates block")
    missing = [k for k in GATE_KEYS if k not in gates]
    if missing:
        raise PromotionError(f"promotion_gates lacks {missing}")
    if gates["enabled"]:
        # auto-promotion is structurally refused: this evaluator only ever
        # reports, and a protocol claiming enabled gates is out of scope
        raise PromotionError(
            "promotion_gates.enabled is true; auto-promotion is not "
            "supported — evaluation is informational only")
    return gates


def _fin(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)) and not isinstance(x, bool) \
            and math.isfinite(x):
        return float(x)
    return None


def _interval_index(records: List[Dict[str, Any]],
                    kind: str) -> Dict[tuple, Dict[str, Any]]:
    out: Dict[tuple, Dict[str, Any]] = {}
    for r in records:
        key = (r["arm"], r["friction"])
        if r.get("kind") != kind or key in out:
            raise PromotionError(f"duplicate or mislabelled {kind} "
                                 f"interval for {key}")
        out[key] = r
    return out


def evaluate_arm(arm: str, gates: Dict[str, Any],
                 arm_blocks: Dict[str, Any],
                 paired: Dict[tuple, Dict[str, Any]],
                 absolute: Dict[tuple, Dict[str, Any]],
                 insufficient_stats: bool,
                 forward_paper_sessions: int) -> Dict[str, Any]:
    """All preregistered gates for one challenger arm; never promotes."""
    def _friction_block(mult: float, why: str) -> Dict[str, Any]:
        # match by numeric value, not string formatting ("2.0" vs "2")
        hits = [k for k in arm_blocks if float(k) == mult]
        if len(hits) != 1:
            raise PromotionError(f"{arm}: friction {mult} required by "
                                 f"{why} matches {hits!r}")
        return arm_blocks[hits[0]]

    base = _friction_block(float(BASE_FRICTION), "the base gates")
    fmult = float(gates["positive_at_friction"])
    stressed = _friction_block(fmult, "positive_at_friction")
    fkey = f"{fmult:g}"

    pnl = base["pnl"]
    completed = int(pnl["completed_trades"])
    expectancy = _fin(pnl["expectancy"])
    pf = _fin(pnl["profit_factor"])
    net_at_stress = _fin(stressed["pnl"]["net_pnl"])
    if net_at_stress is None:
        raise PromotionError(f"{arm}: non-finite net_pnl at {fkey}x")

    abs_rec = absolute.get((arm, BASE_FRICTION))
    pair_rec = paired.get((arm, BASE_FRICTION))
    if abs_rec is None or pair_rec is None:
        raise PromotionError(f"{arm}: statistics lack the base-friction "
                             f"absolute or paired interval")

    def _ci_lower_positive(rec: Dict[str, Any]) -> Dict[str, Any]:
        if insufficient_stats or rec.get("status") != "estimated":
            return {"passed": False, "status": "insufficient",
                    "ci_lower": None}
        lo = _fin((rec.get("ci") or [None])[0])
        if lo is None:
            raise PromotionError(f"{arm}: non-finite CI lower bound")
        return {"passed": lo > 0.0, "status": "estimated", "ci_lower": lo}

    checks: Dict[str, Dict[str, Any]] = {
        "oos_expectancy_positive": {
            "passed": expectancy is not None and expectancy > 0.0,
            "value": expectancy,
        },
        "absolute_ci_lower_positive": _ci_lower_positive(abs_rec),
        "paired_ci_vs_control_lower_positive": _ci_lower_positive(pair_rec),
        "profit_factor_min": {
            "passed": pf is not None and pf >= float(
                gates["profit_factor_min"]),
            "value": pf, "threshold": float(gates["profit_factor_min"]),
        },
        "positive_at_friction": {
            "passed": net_at_stress > 0.0,
            "value": net_at_stress, "friction": fmult,
        },
        "min_completed_trades": {
            "passed": completed >= int(gates["min_completed_trades"]),
            "value": completed,
            "threshold": int(gates["min_completed_trades"]),
        },
        "min_forward_paper_sessions": {
            "passed": forward_paper_sessions >= int(
                gates["min_forward_paper_sessions"]),
            "value": forward_paper_sessions,
            "threshold": int(gates["min_forward_paper_sessions"]),
            "evidence_source": ("none_recorded"
                                if forward_paper_sessions == 0
                                else "operator_supplied"),
        },
    }

    insufficient = (insufficient_stats or completed == 0
                    or forward_paper_sessions
                    < int(gates["min_forward_paper_sessions"]))
    if insufficient:
        # thin or absent evidence can never reach eligibility, and gate
        # failures are still shown rather than masked
        verdict = "insufficient_evidence"
    elif all(c["passed"] for c in checks.values()):
        verdict = "eligible_pending_human_review"
    else:
        verdict = "do_not_promote"
    assert verdict in VERDICTS
    return {"arm": arm, "verdict": verdict,
            "gates_passed": sum(1 for c in checks.values() if c["passed"]),
            "gates_total": len(checks), "checks": checks}


def run_promotion(statistics_path: str, tournament_path: str,
                  protocol_path: str, out_dir: str,
                  forward_paper_sessions: int = 0) -> Dict[str, Any]:
    """Integrity-checked gate evaluation; writes ``promotion_report.json``."""
    if forward_paper_sessions < 0:
        raise PromotionError("forward_paper_sessions must be >= 0")
    pre = verify_protocol(protocol_path)
    protocol = _load_json(protocol_path)
    gates = _gates_block(protocol)

    stats_doc = _load_json(statistics_path)
    results_doc = _load_json(tournament_path)
    tournament_sha = reg.sha256_file(tournament_path)
    statistics_sha = reg.sha256_file(statistics_path)

    for label, doc in (("statistics", stats_doc),
                       ("tournament results", results_doc)):
        pinned = (doc.get("protocol") or {}).get("sha256")
        if pinned != pre["protocol_sha256"]:
            raise PromotionError(
                f"{label} pin protocol {pinned!r} but the live protocol "
                f"hashes to {pre['protocol_sha256']!r}")
    stats_tour_pin = (stats_doc.get("tournament_results")
                      or {}).get("sha256")
    if stats_tour_pin != tournament_sha:
        raise PromotionError(
            f"statistics pin tournament {stats_tour_pin!r} but the "
            f"supplied results hash to {tournament_sha!r}")

    st = stats_doc["statistics"]
    paired = _interval_index(st["paired"], "paired_vs_control")
    absolute = _interval_index(st["absolute"], "absolute")
    insufficient_stats = bool(st["insufficient_data"])

    arms = results_doc["results"]["arms"]
    challengers = sorted(a for a in arms if a != CONTROL_ARM)
    if not challengers:
        raise PromotionError("tournament results contain no challenger arms")
    evaluations = [
        evaluate_arm(arm, gates, arms[arm], paired, absolute,
                     insufficient_stats, forward_paper_sessions)
        for arm in challengers
    ]

    post = verify_protocol(protocol_path)
    doc = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "git_sha": reg.current_git_sha(),
        "protocol": {"path": protocol_path,
                     "sha256": pre["protocol_sha256"]},
        "tournament_results": {"path": tournament_path,
                               "sha256": tournament_sha},
        "statistics": {"path": statistics_path, "sha256": statistics_sha},
        "verification": {"pre": pre, "post": post},
        "gates_preregistered": gates,
        "forward_paper_sessions": forward_paper_sessions,
        "evaluations": evaluations,
        "promotion_performed": False,
        "auto_promotion": "disabled_by_protocol",
        "note": ("Best possible verdict is eligible_pending_human_review; "
                 "promotion is a separate human action and nothing here "
                 "changes any trading behavior."),
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "promotion_report.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    doc["output"] = out_path
    return doc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--statistics", required=True)
    p.add_argument("--tournament", required=True)
    p.add_argument("--protocol", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--forward-paper-sessions", type=int, default=0)
    args = p.parse_args(argv)
    try:
        doc = run_promotion(args.statistics, args.tournament,
                            args.protocol, args.out_dir,
                            forward_paper_sessions=args.forward_paper_sessions)
    except (ProtocolError, PromotionError) as e:
        print(json.dumps({"status": "failed", "error": str(e)}, indent=2))
        return 1
    print(json.dumps({
        "status": "ok",
        "promotion_performed": False,
        "verdicts": {e["arm"]: e["verdict"] for e in doc["evaluations"]},
        "gates_passed": {e["arm"]: f"{e['gates_passed']}/{e['gates_total']}"
                         for e in doc["evaluations"]},
        "output": doc["output"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
