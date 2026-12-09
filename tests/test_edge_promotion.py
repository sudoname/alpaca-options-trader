"""Tests for oracle/ml/edge_promotion.py (gate evaluation, no promotion).

Covers the promotion acceptance list:
  * frozen gate-block validation (missing block/keys, enabled:true refused)
  * per-arm verdict logic: eligible_pending_human_review only when every
    gate passes with adequate forward evidence; any failed gate =>
    do_not_promote; thin/absent evidence => insufficient_evidence with
    failures still shown (never masked, never relaxed)
  * CI gates read Bonferroni lower bounds; insufficient statistics make
    them unpassable
  * structural fail-closed on missing frictions/intervals/duplicates
  * real-artifact end-to-end run: integrity pins, promotion_performed
    False, every arm insufficient_evidence (0 forward paper sessions)
  * tamper detection on the statistics->tournament pin

Nothing here can promote anything; the module has no such code path.
"""
from __future__ import annotations

import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oracle.ml import edge_promotion as ep  # noqa: E402

GATES = {
    "enabled": False,
    "oos_expectancy_positive": True,
    "absolute_ci_lower_positive": True,
    "paired_ci_vs_control_lower_positive": True,
    "profit_factor_min": 1.2,
    "positive_at_friction": 1.5,
    "min_completed_trades": 200,
    "min_forward_paper_sessions": 30,
}


def _pnl(completed=250, expectancy=2.5, pf=1.5, net=600.0):
    return {"pnl": {"completed_trades": completed, "expectancy": expectancy,
                    "profit_factor": pf, "net_pnl": net}}


def _blocks(net_15=150.0, **base):
    return {"1.0": _pnl(**base), "1.5": _pnl(net=net_15), "2.0": _pnl()}


def _rec(kind, lo=1.0, hi=9.0, status="estimated", arm="a", friction="1.0"):
    return {"kind": kind, "arm": arm, "friction": friction,
            "status": status, "ci": None if status != "estimated"
            else [lo, hi]}


def _intervals(lo_abs=1.0, lo_pair=1.0, status="estimated"):
    paired = {("a", "1.0"): _rec("paired_vs_control", lo=lo_pair,
                                 status=status)}
    absolute = {("a", "1.0"): _rec("absolute", lo=lo_abs, status=status)}
    return paired, absolute


def _eval(blocks=None, paired=None, absolute=None, insufficient=False,
          forward=30, gates=None):
    if paired is None or absolute is None:
        paired, absolute = _intervals()
    return ep.evaluate_arm("a", gates or GATES, blocks or _blocks(),
                           paired, absolute, insufficient, forward)


# --------------------------------------------------------------------------- #
# A. gate-block validation
# --------------------------------------------------------------------------- #

def test_gates_block_missing():
    with pytest.raises(ep.PromotionError, match="promotion_gates"):
        ep._gates_block({"statistics": {}})


def test_gates_block_missing_key():
    g = {k: v for k, v in GATES.items() if k != "profit_factor_min"}
    with pytest.raises(ep.PromotionError, match="profit_factor_min"):
        ep._gates_block({"promotion_gates": g})


def test_gates_block_enabled_true_refused():
    g = dict(GATES, enabled=True)
    with pytest.raises(ep.PromotionError, match="auto-promotion"):
        ep._gates_block({"promotion_gates": g})


def test_gates_block_ok_passthrough():
    assert ep._gates_block({"promotion_gates": GATES}) == GATES


# --------------------------------------------------------------------------- #
# B. verdict logic
# --------------------------------------------------------------------------- #

def test_all_gates_pass_is_eligible_pending_human_review_only():
    out = _eval()
    assert out["verdict"] == "eligible_pending_human_review"
    assert out["gates_passed"] == out["gates_total"] == 7
    # structurally: no other field claims promotion
    assert "promote" not in json.dumps(out).lower()


@pytest.mark.parametrize("blocks,which", [
    (_blocks(expectancy=-0.5), "oos_expectancy_positive"),
    (_blocks(pf=1.19), "profit_factor_min"),
    (_blocks(net_15=-1.0), "positive_at_friction"),
    (_blocks(completed=199), "min_completed_trades"),
])
def test_single_failed_gate_is_do_not_promote(blocks, which):
    out = _eval(blocks=blocks)
    assert out["verdict"] == "do_not_promote"
    assert out["checks"][which]["passed"] is False
    assert out["gates_passed"] == 6


@pytest.mark.parametrize("lo_abs,lo_pair,which", [
    (-0.1, 1.0, "absolute_ci_lower_positive"),
    (0.0, 1.0, "absolute_ci_lower_positive"),
    (1.0, -0.1, "paired_ci_vs_control_lower_positive"),
])
def test_ci_lower_bound_gates(lo_abs, lo_pair, which):
    paired, absolute = _intervals(lo_abs=lo_abs, lo_pair=lo_pair)
    out = _eval(paired=paired, absolute=absolute)
    assert out["verdict"] == "do_not_promote"
    assert out["checks"][which]["passed"] is False


def test_zero_forward_sessions_is_insufficient_but_failures_shown():
    out = _eval(blocks=_blocks(pf=0.9), forward=0)
    assert out["verdict"] == "insufficient_evidence"
    assert out["checks"]["profit_factor_min"]["passed"] is False
    assert out["checks"]["min_forward_paper_sessions"]["passed"] is False
    assert (out["checks"]["min_forward_paper_sessions"]["evidence_source"]
            == "none_recorded")


def test_thin_forward_sessions_cannot_reach_eligible():
    # all numeric gates pass, but 29 < 30 forward sessions
    out = _eval(forward=29)
    assert out["verdict"] == "insufficient_evidence"


def test_insufficient_statistics_blocks_ci_gates():
    paired, absolute = _intervals(status="insufficient_sessions")
    out = _eval(paired=paired, absolute=absolute, insufficient=True)
    assert out["verdict"] == "insufficient_evidence"
    for k in ("absolute_ci_lower_positive",
              "paired_ci_vs_control_lower_positive"):
        assert out["checks"][k] == {"passed": False,
                                    "status": "insufficient",
                                    "ci_lower": None}


def test_zero_completed_trades_is_insufficient():
    out = _eval(blocks=_blocks(completed=0, expectancy=None, pf=None))
    assert out["verdict"] == "insufficient_evidence"
    assert out["checks"]["min_completed_trades"]["passed"] is False


# --------------------------------------------------------------------------- #
# C. structural fail-closed
# --------------------------------------------------------------------------- #

def test_missing_stress_friction_fails_closed():
    blocks = {"1.0": _pnl()}
    with pytest.raises(ep.PromotionError, match="positive_at_friction"):
        _eval(blocks=blocks)


def test_friction_matched_numerically_not_textually():
    blocks = {"1.0": _pnl(), "1.50": _pnl(net=150.0)}
    out = _eval(blocks=blocks)       # "1.50" == 1.5 numerically
    assert out["checks"]["positive_at_friction"]["passed"] is True


def test_missing_interval_fails_closed():
    paired, absolute = _intervals()
    with pytest.raises(ep.PromotionError, match="interval"):
        _eval(paired={}, absolute=absolute)


def test_duplicate_interval_fails_closed():
    recs = [_rec("absolute"), _rec("absolute")]
    with pytest.raises(ep.PromotionError, match="duplicate"):
        ep._interval_index(recs, "absolute")


def test_mislabelled_interval_kind_fails_closed():
    with pytest.raises(ep.PromotionError, match="mislabelled"):
        ep._interval_index([_rec("paired_vs_control")], "absolute")


def test_negative_forward_sessions_rejected():
    with pytest.raises(ep.PromotionError, match="forward_paper_sessions"):
        ep.run_promotion("x", "y", "z", "w", forward_paper_sessions=-1)


# --------------------------------------------------------------------------- #
# D. real frozen artifacts (skipped when absent)
# --------------------------------------------------------------------------- #

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOCOL = os.path.join(ROOT, "artifacts", "edge", "protocol_spy_60m.json")
TOURNAMENT = os.path.join(ROOT, "artifacts", "edge", "tournament_spy_60m",
                          "tournament_results.json")
STATISTICS = os.path.join(ROOT, "artifacts", "edge", "statistics_spy_60m",
                          "statistics.json")
HAVE_REAL = all(os.path.exists(p) for p in (PROTOCOL, TOURNAMENT, STATISTICS))


@pytest.mark.skipif(not HAVE_REAL, reason="frozen artifacts not present")
def test_real_run_no_arm_eligible(tmp_path):
    doc = ep.run_promotion(STATISTICS, TOURNAMENT, PROTOCOL, str(tmp_path))
    assert doc["promotion_performed"] is False
    assert doc["auto_promotion"] == "disabled_by_protocol"
    assert doc["gates_preregistered"]["enabled"] is False
    evals = {e["arm"]: e for e in doc["evaluations"]}
    assert set(evals) == {"black_scholes", "crr", "neural_network",
                          "lightgbm", "ensemble"}
    # zero forward paper sessions: every arm is insufficient_evidence and
    # no arm passes all gates regardless
    for e in evals.values():
        assert e["verdict"] == "insufficient_evidence"
        assert e["gates_passed"] < e["gates_total"]
    # known spot values: nn is the only arm with positive 1.0x expectancy
    assert evals["neural_network"]["checks"][
        "oos_expectancy_positive"]["passed"] is True
    assert evals["black_scholes"]["checks"][
        "oos_expectancy_positive"]["passed"] is False
    # the written report round-trips and carries both pins
    on_disk = json.load(open(doc["output"], encoding="utf-8"))
    assert on_disk["protocol"]["sha256"] == doc["protocol"]["sha256"]
    assert on_disk["statistics"]["sha256"] == doc["statistics"]["sha256"]


@pytest.mark.skipif(not HAVE_REAL, reason="frozen artifacts not present")
def test_real_run_rejects_tampered_tournament(tmp_path):
    tampered = tmp_path / "tournament_results.json"
    results = json.load(open(TOURNAMENT, encoding="utf-8"))
    results = copy.deepcopy(results)
    results["results"]["arms"]["control"]["1.0"]["pnl"]["net_pnl"] += 1.0
    tampered.write_text(json.dumps(results), encoding="utf-8")
    with pytest.raises(ep.PromotionError, match="pin"):
        ep.run_promotion(STATISTICS, str(tampered), PROTOCOL,
                         str(tmp_path / "out"))
