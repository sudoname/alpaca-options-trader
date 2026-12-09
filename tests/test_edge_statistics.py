"""P0-5 statistics tests: paired session-block bootstrap with a
33-comparison Bonferroni family (oracle/ml/edge_statistics.py).

Covers the master-prompt statistical acceptance list:
  * paired deltas vs the frozen control AND absolute intervals per arm
  * Bonferroni tail = alpha / (2 * total_comparisons) over the FULL
    preregistered family (frozen family block must match, else fail closed)
  * >= 20,000 resamples, deterministic seed, shared resample indices
  * zero-trade sessions included at 0.0
  * explicit insufficient-data status (< 2 sessions)
  * fail-closed on session divergence, non-finite pnl, arm-set mismatch,
    family mismatch, undersized n_boot, wrong method/correction
  * end-to-end run against the real frozen artifacts when present

All synthetic fixtures; nothing here is evidence of profitability.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oracle.ml import edge_statistics as es  # noqa: E402

SESSIONS = ["2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13",
            "2026-11-16"]
ZERO_SESSION = "2026-11-12"          # every arm books 0.0 here
FKEYS = ["1.0", "2.0"]
CHALLENGERS = ["alpha_arm", "beta_arm"]

CONTROL_DAILY = {"2026-11-10": 40.0, "2026-11-11": -25.0,
                 ZERO_SESSION: 0.0, "2026-11-13": 10.0,
                 "2026-11-16": -5.0}


def _protocol(challengers=CHALLENGERS, fkeys=FKEYS, *, n_boot=20000,
              seed=42, alpha=0.05, **over):
    n_paired = len(challengers) * len(fkeys)
    n_abs = (len(challengers) + 1) * len(fkeys)
    st = {
        "method": "paired_session_block_bootstrap_vs_control",
        "include_zero_trade_sessions": True,
        "insufficient_data_rule":
            "fewer than 2 sessions -> status insufficient_sessions",
        "n_boot": n_boot, "seed": seed, "alpha": alpha,
        "challengers": list(challengers),
        "family": {"paired_intervals": n_paired,
                   "absolute_intervals": n_abs,
                   "total_comparisons": n_paired + n_abs,
                   "correction": "bonferroni"},
    }
    st.update(over)
    return {"statistics": st}


def _results(arm_daily, sessions=SESSIONS, fkeys=FKEYS):
    """Tournament-results shape; same daily table reused per friction."""
    arms = {}
    for arm, daily in arm_daily.items():
        arms[arm] = {fk: {"daily_pnl": dict(daily)} for fk in fkeys}
    return {"results": {"sessions": list(sessions),
                        "frictions": list(fkeys), "arms": arms}}


def _shift(daily, c):
    return {s: v + c for s, v in daily.items()}


BASIC = _results({"control": CONTROL_DAILY,
                  "alpha_arm": _shift(CONTROL_DAILY, 5.0),
                  "beta_arm": _shift(CONTROL_DAILY, -3.0)})


# --------------------------------------------------------------------------- #
# A. family size, Bonferroni tail, record layout
# --------------------------------------------------------------------------- #

def test_family_counts_and_bonferroni_tail():
    out = es.compute_statistics(BASIC, _protocol())
    assert out["family"] == {"paired_intervals": 4, "absolute_intervals": 6,
                             "total_comparisons": 10}
    assert out["per_interval_tail"] == pytest.approx(0.05 / (2 * 10))
    assert len(out["paired"]) == 4 and len(out["absolute"]) == 6
    for rec in out["paired"] + out["absolute"]:
        assert rec["comparisons"] == 10
        assert rec["n_boot"] == 20000
        assert rec["status"] == "estimated"
        assert rec["sessions"] == len(SESSIONS)
    # paired records never include the control itself
    assert all(r["arm"] != "control" for r in out["paired"])
    assert {r["arm"] for r in out["absolute"]} == {"control", *CHALLENGERS}


def test_family_mismatch_fails_closed():
    proto = _protocol()
    proto["statistics"]["family"]["total_comparisons"] = 33
    with pytest.raises(es.StatisticsError, match="family"):
        es.compute_statistics(BASIC, proto)


# --------------------------------------------------------------------------- #
# B. paired delta correctness (constant shift -> degenerate interval)
# --------------------------------------------------------------------------- #

def test_constant_shift_recovers_exact_delta():
    out = es.compute_statistics(BASIC, _protocol())
    for rec in out["paired"]:
        want = 5.0 if rec["arm"] == "alpha_arm" else -3.0
        assert rec["mean_daily"] == pytest.approx(want)
        # constant per-session delta: every bootstrap draw equals it
        assert rec["ci"][0] == pytest.approx(want)
        assert rec["ci"][1] == pytest.approx(want)
        assert rec["positive_lower_bound"] is (want > 0)
    assert out["summary"]["paired_improvements_supported"] == [
        "alpha_arm@1.0", "alpha_arm@2.0"]


def test_absolute_interval_brackets_sample_mean():
    out = es.compute_statistics(BASIC, _protocol())
    for rec in out["absolute"]:
        lo, hi = rec["ci"]
        assert lo <= rec["mean_daily"] <= hi
        assert lo < hi            # varied sessions -> non-degenerate CI
        assert rec["positive_lower_bound"] is (lo > 0)


def test_all_positive_arm_gets_positive_lower_bound():
    daily = {s: 10.0 + i for i, s in enumerate(SESSIONS)}
    res = _results({"control": CONTROL_DAILY,
                    "alpha_arm": daily,
                    "beta_arm": _shift(CONTROL_DAILY, 0.0)})
    out = es.compute_statistics(res, _protocol())
    for rec in out["absolute"]:
        if rec["arm"] == "alpha_arm":
            assert rec["ci"][0] > 0 and rec["positive_lower_bound"] is True
    assert set(out["summary"]["absolute_positive_lower_bounds"]) == {
        "alpha_arm@1.0", "alpha_arm@2.0"}


# --------------------------------------------------------------------------- #
# C. zero-trade sessions and determinism
# --------------------------------------------------------------------------- #

def test_zero_trade_session_included_in_resampling():
    out = es.compute_statistics(BASIC, _protocol())
    ctl = next(r for r in out["absolute"]
               if r["arm"] == "control" and r["friction"] == "1.0")
    # mean over 5 sessions INCLUDING the 0.0 one: 20/5, not 20/4
    assert ctl["mean_daily"] == pytest.approx(20.0 / 5)
    assert out["sessions"] == SESSIONS


def test_missing_zero_session_fails_closed():
    broken = _results({"control": {s: v for s, v in CONTROL_DAILY.items()
                                   if s != ZERO_SESSION},
                       "alpha_arm": _shift(CONTROL_DAILY, 5.0),
                       "beta_arm": _shift(CONTROL_DAILY, -3.0)})
    with pytest.raises(es.StatisticsError, match="diverge"):
        es.compute_statistics(broken, _protocol())


def test_deterministic_across_runs():
    a = es.compute_statistics(BASIC, _protocol())
    b = es.compute_statistics(BASIC, _protocol())
    assert a["paired"] == b["paired"]
    assert a["absolute"] == b["absolute"]


def test_seed_changes_draws():
    # many sessions with distinct values: the extreme Bonferroni tail then
    # lands on non-degenerate order statistics that depend on the resample
    # indices, so different protocol seeds must move the intervals.  (With
    # only 5 discrete sessions the tail saturates at the min/max draw and
    # seeds cannot be distinguished.)
    rng = np.random.default_rng(0)
    sessions = [f"2026-10-{d:02d}" for d in range(1, 26)]
    ctl = {s: float(v) for s, v in zip(sessions, rng.normal(0, 50, 25))}
    noisy = _results({"control": ctl,
                      "alpha_arm": {s: v * 1.7 + 11.0
                                    for s, v in ctl.items()},
                      "beta_arm": _shift(ctl, -3.0)},
                     sessions=sessions)
    a = es.compute_statistics(noisy, _protocol(seed=42))
    b = es.compute_statistics(noisy, _protocol(seed=43))
    cis_a = [r["ci"] for r in a["paired"] if r["arm"] == "alpha_arm"]
    cis_b = [r["ci"] for r in b["paired"] if r["arm"] == "alpha_arm"]
    assert cis_a != cis_b


# --------------------------------------------------------------------------- #
# D. insufficient data
# --------------------------------------------------------------------------- #

def test_single_session_reports_insufficient():
    one = _results({"control": {"2026-11-10": 12.0},
                    "alpha_arm": {"2026-11-10": 20.0},
                    "beta_arm": {"2026-11-10": -4.0}},
                   sessions=["2026-11-10"])
    out = es.compute_statistics(one, _protocol())
    assert out["insufficient_data"] is True
    for rec in out["paired"] + out["absolute"]:
        assert rec["status"] == "insufficient_sessions"
        assert rec["ci"] is None and rec["mean_daily"] is None
        assert rec["positive_lower_bound"] is None
    assert out["summary"]["paired_improvements_supported"] == []
    assert out["summary"]["absolute_positive_lower_bounds"] == []


# --------------------------------------------------------------------------- #
# E. fail-closed integrity paths
# --------------------------------------------------------------------------- #

def test_nonfinite_pnl_fails_closed():
    bad = _results({"control": dict(CONTROL_DAILY,
                                    **{ZERO_SESSION: float("nan")}),
                    "alpha_arm": _shift(CONTROL_DAILY, 5.0),
                    "beta_arm": _shift(CONTROL_DAILY, -3.0)})
    with pytest.raises(es.StatisticsError, match="non-finite"):
        es.compute_statistics(bad, _protocol())


def test_arm_set_mismatch_fails_closed():
    extra = _results({"control": CONTROL_DAILY,
                      "alpha_arm": _shift(CONTROL_DAILY, 5.0),
                      "beta_arm": _shift(CONTROL_DAILY, -3.0),
                      "rogue": _shift(CONTROL_DAILY, 1.0)})
    with pytest.raises(es.StatisticsError, match="diverge"):
        es.compute_statistics(extra, _protocol())


def test_missing_friction_fails_closed():
    res = _results({"control": CONTROL_DAILY,
                    "alpha_arm": _shift(CONTROL_DAILY, 5.0),
                    "beta_arm": _shift(CONTROL_DAILY, -3.0)})
    del res["results"]["arms"]["beta_arm"]["2.0"]
    with pytest.raises(es.StatisticsError, match="friction"):
        es.compute_statistics(res, _protocol())


@pytest.mark.parametrize("over,match", [
    ({"n_boot": 1000}, "n_boot"),
    ({"method": "unpaired_t_test"}, "method"),
    ({"include_zero_trade_sessions": False}, "zero-trade"),
    ({"alpha": 0.0}, "alpha"),
])
def test_protocol_stats_block_fails_closed(over, match):
    with pytest.raises(es.StatisticsError, match=match):
        es.compute_statistics(BASIC, _protocol(**over))


def test_non_bonferroni_correction_fails_closed():
    proto = _protocol()
    proto["statistics"]["family"]["correction"] = "none"
    with pytest.raises(es.StatisticsError, match="correction"):
        es.compute_statistics(BASIC, proto)


# --------------------------------------------------------------------------- #
# F. end-to-end against the real frozen artifacts (local-only)
# --------------------------------------------------------------------------- #

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROTO = os.path.join(_ROOT, "artifacts", "edge", "protocol_spy_60m.json")
_TOURN = os.path.join(_ROOT, "artifacts", "edge", "tournament_spy_60m",
                      "tournament_results.json")

needs_artifacts = pytest.mark.skipif(
    not (os.path.exists(_PROTO) and os.path.exists(_TOURN)),
    reason="frozen research artifacts not present")


@needs_artifacts
def test_real_run_produces_full_33_comparison_family(tmp_path):
    doc = es.run_statistics(_TOURN, _PROTO, str(tmp_path))
    st = doc["statistics"]
    assert st["family"] == {"paired_intervals": 15,
                            "absolute_intervals": 18,
                            "total_comparisons": 33}
    assert st["per_interval_tail"] == pytest.approx(0.05 / 66)
    assert st["n_boot"] == 20000 and st["seed"] == 42
    assert st["insufficient_data"] is False
    assert doc["promotion_eligible"] is False
    assert doc["verification"]["pre"]["protocol_sha256"] == \
        doc["verification"]["post"]["protocol_sha256"]
    saved = json.load(open(os.path.join(str(tmp_path), "statistics.json"),
                           encoding="utf-8"))
    assert saved["statistics"]["family"]["total_comparisons"] == 33


@needs_artifacts
def test_real_run_rejects_tampered_protocol_pin(tmp_path):
    results = json.load(open(_TOURN, encoding="utf-8"))
    results["protocol"]["sha256"] = "0" * 64
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(results), encoding="utf-8")
    with pytest.raises(es.StatisticsError, match="pin"):
        es.run_statistics(str(tampered), _PROTO, str(tmp_path / "out"))
