"""P0-4 tournament tests: oracle/ml/edge_tournament.py.

Covers the master-prompt section 6 acceptance list:
  * mutually exclusive terminal categories and the accounting identities
    (eligible == sum of terminals, submitted == filled + missed,
    filled == completed + unresolved), asserted per arm per friction
  * realized execution: recorded ask/bid crossed, friction-scaled
    slippage + fees, missed_fill / unresolved mapping, fail-closed on
    quotes that are classified ok but not executable
  * frozen-forecast handling: refusals are terminal and never
    substituted; missing forecast rows fail closed
  * lightgbm direction gate (call/put, below-threshold, invalid
    prediction on non-finite / out-of-range probabilities)
  * ev arms: scenario_unavailable on missing history, bs/crr replay on
    the same synthetic scenario inputs, determinism of the whole replay
  * protocol-driven config: time-exit horizon -> max_steps with barriers
    disabled; cost mapping; arm-spec validation fails closed
  * id-set and contract-identity integrity (duplicates, divergence,
    pinned-contract mismatch, unknown session)

All fixtures are synthetic; nothing here is evidence of profitability.
"""
from __future__ import annotations

import copy
import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from oracle.ml import edge_tournament as et  # noqa: E402
from oracle.ml import valuation as val  # noqa: E402

UTC = timezone.utc
SESSION = "2026-11-10"
ZERO_SESSION = "2026-11-11"          # in the protocol list, no candidates
SESSIONS = [SESSION, ZERO_SESSION]
SYMBOL_C = "SPY261218C00600000"
SYMBOL_P = "SPY261218P00600000"
POLICY = {"type": "time_exit", "horizon_minutes": 60.0, "latency_s": 2.0,
          "max_entry_wait_s": 180.0, "max_exit_wait_s": 900.0}
EXECUTION = {"fee_per_contract": 0.65, "slippage_per_share": 0.01,
             "frictions": [1.0, 1.5, 2.0]}
FRICTIONS = [1.0, 1.5, 2.0]
FKEYS = ["1.0", "1.5", "2.0"]


def _ts(minute: int = 0) -> datetime:
    # 15:00 UTC == 10:00 ET, inside the SESSION trading day
    return (datetime.fromisoformat(SESSION).replace(tzinfo=UTC)
            + timedelta(hours=15, minutes=minute))


def _obs(n: int = 45):
    """Same-session 5-minute observations ending just before _ts(0)."""
    out = []
    for i in range(n):
        t = _ts(0) - timedelta(minutes=5 * (n - i))
        price = 600.0 * (1.0 + 0.0004 * ((i * 7919) % 11 - 5))
        out.append((t, t, price))
    return out


OBS = {"SPY": _obs()}

CONFIG = et.tournament_config(
    POLICY, base=val.ValuationConfig(n_paths=64, min_history_returns=10))
COST = et.cost_config_from_protocol(EXECUTION)


def _inf_row(did: str, *, symbol: str = SYMBOL_C, minute: int = 0,
             session: str = SESSION, contract="parse", **feat):
    features = {"quote_mid": 2.0, "spread_abs": 0.2, "dte_days": 38.0,
                "underlying_price": 600.0}
    features.update(feat)
    return {
        "decision_id": did,
        "symbol": symbol,
        "underlying": "SPY",
        "session": session,
        "kind": "candidate",
        "decision_at": _ts(minute).isoformat(),
        "features": features,
        "contract": (val.parse_occ_symbol(symbol) if contract == "parse"
                     else contract),
    }


def _out_row(did: str, *, entry_cls="ok", exit_cls="ok",
             entry_ask=2.10, entry_bid=1.90, exit_bid=2.30, exit_ask=2.50,
             session: str = SESSION):
    return {
        "decision_id": did,
        "session": session,
        "entry": {"classification": entry_cls, "ask": entry_ask,
                  "bid": entry_bid},
        "exit": {"classification": exit_cls, "ask": exit_ask,
                 "bid": exit_bid},
        "exit_policy": dict(POLICY),
    }


def _fc(available=True, p_up=0.55, p_down=0.25, reason=None, **extra):
    d = {"available": available, "p_up": p_up, "p_down": p_down,
         "horizon": "60m", "rv_forecast": 0.0028, "quantiles": {}}
    if reason is not None:
        d["reason"] = reason
    d.update(extra)
    return d


def _fc_row(did: str, models: dict):
    return {"decision_id": did, "forecasts": models}


CONTROL = {"control": {"rule": "trade_every_accepted_candidate"}}


def _replay(inf, out, fc=(), arms=None, **over):
    kw = dict(arm_specs=arms or CONTROL, config=CONFIG, cost_cfg=COST,
              underlying_obs=OBS, sessions=SESSIONS, base_seed=42,
              frictions=FRICTIONS)
    kw.update(over)
    return et.replay_tournament(list(inf), list(out), list(fc), **kw)


# --------------------------------------------------------------------------- #
# A. protocol-driven configuration
# --------------------------------------------------------------------------- #

def test_tournament_config_time_exit_and_barriers():
    cfg = et.tournament_config(POLICY)
    assert cfg.max_steps == 12                 # 60m / 5m
    assert cfg.stop_loss_pct == et._BARRIER_DISABLED_PCT
    assert cfg.take_profit_pct == et._BARRIER_DISABLED_PCT
    assert cfg.qty == 1


@pytest.mark.parametrize("policy", [
    {"type": "trailing_stop", "horizon_minutes": 60.0},
    {"type": "time_exit", "horizon_minutes": 7.0},     # not a 5m multiple
    {"type": "time_exit", "horizon_minutes": 0.0},
    {"type": "time_exit", "horizon_minutes": None},
])
def test_tournament_config_fails_closed(policy):
    with pytest.raises(et.TournamentError):
        et.tournament_config(policy)


def test_cost_config_mapping():
    assert COST.occ_fee_per_contract == 0.65
    assert COST.slippage_per_contract == 0.01
    assert COST.commission_per_contract == 0.0
    with pytest.raises(et.TournamentError):
        et.cost_config_from_protocol({"fee_per_contract": -1.0,
                                      "slippage_per_share": 0.01})
    with pytest.raises(et.TournamentError):
        et.cost_config_from_protocol({"fee_per_contract": 0.65})


def test_arm_specs_from_real_protocol_shape():
    manifest = {"arms": {
        "control": {"decision_rule": "trade_every_accepted_candidate"},
        "black_scholes": {"decision_rule": "ev_positive_after_costs",
                          "valuation": "bs_mark_matrix", "forecast": None},
        "crr": {"decision_rule": "ev_positive_after_costs",
                "valuation": "crr_mark_matrix", "forecast": None},
        "neural_network": {"decision_rule": "ev_positive_after_costs",
                           "valuation": "bs_mark_matrix",
                           "forecast": "mlp_60m_v2"},
        "lightgbm": {"decision_rule": "direction_gate", "delta": 0.1,
                     "forecast": "gbm_60m_edge_v1"},
        "ensemble": {"decision_rule": "ev_positive_after_costs",
                     "valuation": "bs_mark_matrix",
                     "forecast": "ensemble_60m_edge_v1"},
    }}
    specs = et._arm_specs(manifest)
    assert specs["black_scholes"]["mark_model"] == "bs"
    assert specs["crr"]["mark_model"] == "crr"
    assert specs["lightgbm"]["delta"] == 0.1
    assert specs["neural_network"]["forecast_model"] == "mlp_60m_v2"


@pytest.mark.parametrize("arms", [
    {"mystery": {"decision_rule": "trade_every_accepted_candidate"}},
    {"control": {"decision_rule": "ev_positive_after_costs"}},
    {"crr": {"decision_rule": "direction_gate"}},
    {"lightgbm": {"decision_rule": "direction_gate", "delta": 1.5,
                  "forecast": "m"}},
    {"lightgbm": {"decision_rule": "direction_gate", "delta": 0.1,
                  "forecast": None}},
    {"ensemble": {"decision_rule": "ev_positive_after_costs",
                  "valuation": "bs_mark_matrix", "forecast": None}},
])
def test_arm_specs_fail_closed(arms):
    with pytest.raises(et.TournamentError):
        et._arm_specs({"arms": arms})


# --------------------------------------------------------------------------- #
# B. realized execution
# --------------------------------------------------------------------------- #

def test_realized_execution_formula_and_friction_scaling():
    out = _out_row("d1")
    for f in FRICTIONS:
        cat, pnl = et.realized_execution(out, f, COST)
        assert cat == "completed"
        expected = ((2.30 - 0.01 * f) - (2.10 + 0.01 * f)) * 100.0 \
            - 2.0 * 0.65 * f
        assert pnl == pytest.approx(expected)
    # spot values: spread genuinely crossed, slippage+fees friction-scaled
    assert et.realized_execution(out, 1.0, COST)[1] == pytest.approx(16.7)
    assert et.realized_execution(out, 2.0, COST)[1] == pytest.approx(13.4)


def test_realized_execution_exit_floor_at_zero():
    out = _out_row("d1", exit_bid=0.005)
    cat, pnl = et.realized_execution(out, 1.0, COST)
    assert cat == "completed"
    assert pnl == pytest.approx((0.0 - 2.11) * 100.0 - 1.30)


def test_realized_execution_missed_and_unresolved():
    assert et.realized_execution(_out_row("d", entry_cls="no_quote"),
                                 1.0, COST) == ("missed_fill", None)
    assert et.realized_execution(_out_row("d", exit_cls="stale"),
                                 1.0, COST) == ("unresolved", None)
    # entry failure takes precedence (never filled -> exit irrelevant)
    assert et.realized_execution(
        _out_row("d", entry_cls="crossed", exit_cls="stale"),
        1.0, COST) == ("missed_fill", None)


@pytest.mark.parametrize("kw", [
    {"entry_ask": 0.0}, {"entry_ask": None}, {"entry_ask": float("nan")},
    {"exit_bid": -0.1}, {"exit_bid": None},
])
def test_realized_execution_fails_closed_on_bad_ok_quotes(kw):
    with pytest.raises(et.TournamentError):
        et.realized_execution(_out_row("d", **kw), 1.0, COST)


# --------------------------------------------------------------------------- #
# C. frozen-forecast handling
# --------------------------------------------------------------------------- #

LGBM = {"lightgbm": {"rule": "direction_gate", "delta": 0.1,
                     "forecast_model": "gbm_v"}}


def test_refusal_is_terminal_and_never_substituted():
    inf = [_inf_row("d1")]
    out = [_out_row("d1")]
    fc = [_fc_row("d1", {"gbm_v": _fc(available=False,
                                      reason="stale_features")})]
    rep = _replay(inf, out, fc, arms=LGBM)
    for k in FKEYS:
        blk = rep["arms"]["lightgbm"][k]
        assert blk["counts"]["forecast_refused"] == 1
        assert blk["counts"]["completed"] == 0
        assert blk["counts"]["accepted"] == 0
        assert blk["abstain_reasons"] == {"refused:stale_features": 1}


def test_missing_forecast_row_fails_closed():
    inf = [_inf_row("d1")]
    out = [_out_row("d1")]
    fc = [_fc_row("d1", {"other_model": _fc()})]
    with pytest.raises(et.TournamentError, match="lack model"):
        _replay(inf, out, fc, arms=LGBM)


def test_forecast_id_set_divergence_fails_closed_only_when_needed():
    inf = [_inf_row("d1")]
    out = [_out_row("d1")]
    with pytest.raises(et.TournamentError, match="forecasts/inference"):
        _replay(inf, out, [], arms=LGBM)
    # control-only tournaments need no forecasts at all
    rep = _replay(inf, out, [], arms=CONTROL)
    assert rep["arms"]["control"]["1.0"]["counts"]["completed"] == 1


# --------------------------------------------------------------------------- #
# D. lightgbm direction gate
# --------------------------------------------------------------------------- #

def test_direction_gate_call_and_put():
    assert et._direction_decision(_fc(p_up=0.55, p_down=0.25), "call",
                                  0.1) == ("accepted", None)
    assert et._direction_decision(_fc(p_up=0.55, p_down=0.50), "call",
                                  0.1) == ("below_threshold",
                                           "direction_gate")
    assert et._direction_decision(_fc(p_up=0.20, p_down=0.60), "put",
                                  0.1) == ("accepted", None)
    assert et._direction_decision(_fc(p_up=0.55, p_down=0.25), "put",
                                  0.1) == ("below_threshold",
                                           "direction_gate")


@pytest.mark.parametrize("bad", [
    {"p_up": None}, {"p_up": float("nan")}, {"p_up": 1.5},
    {"p_down": -0.1}, {"p_down": "x"},
])
def test_direction_gate_invalid_prediction(bad):
    cat, reason = et._direction_decision(_fc(**bad), "call", 0.1)
    assert cat == "invalid_prediction"
    assert reason


def test_direction_gate_in_replay_put_and_invalid():
    inf = [_inf_row("c1"), _inf_row("p1", symbol=SYMBOL_P, minute=5),
           _inf_row("x1", minute=10)]
    out = [_out_row("c1"), _out_row("p1"), _out_row("x1")]
    fc = [_fc_row("c1", {"gbm_v": _fc(p_up=0.55, p_down=0.25)}),
          _fc_row("p1", {"gbm_v": _fc(p_up=0.55, p_down=0.25)}),
          _fc_row("x1", {"gbm_v": _fc(p_up=None)})]
    rep = _replay(inf, out, fc, arms=LGBM)
    blk = rep["arms"]["lightgbm"]["1.5"]
    assert blk["counts"]["completed"] == 1          # the call accepted
    assert blk["counts"]["below_threshold"] == 1    # the put gated out
    assert blk["counts"]["invalid_prediction"] == 1
    assert blk["below_threshold_reasons"]["direction_gate"] == 1


# --------------------------------------------------------------------------- #
# E. control arm, identities, zero-trade sessions
# --------------------------------------------------------------------------- #

def test_control_trades_everything_and_identities_hold():
    inf = [_inf_row(f"d{i}", minute=5 * i) for i in range(4)]
    out = [_out_row("d0"),
           _out_row("d1", entry_cls="no_quote"),
           _out_row("d2", exit_cls="stale"),
           _out_row("d3", exit_bid=1.50)]
    rep = _replay(inf, out)
    assert rep["eligible_candidates"] == 4
    assert rep["sessions"] == sorted(SESSIONS)
    assert rep["frictions"] == FKEYS
    for k in FKEYS:
        blk = rep["arms"]["control"][k]
        c = blk["counts"]
        assert c["accepted"] == c["submitted"] == 4
        assert c["missed_fill"] == 1
        assert c["unresolved"] == 1
        assert c["completed"] == 2
        assert c["filled"] == 3
        assert sum(c[cat] for cat in et.TERMINAL_CATEGORIES) == 4
        assert all(blk["identities"].values())
        assert blk["promotion_eligible"] is False
        # zero-trade session present with 0.0 pnl
        assert blk["daily_pnl"][ZERO_SESSION] == 0.0
    blk = rep["arms"]["control"]["1.0"]
    assert blk["pnl"]["completed_trades"] == 2
    # d0: +16.7 ; d3: (1.49-2.11)*100-1.30 = -63.3
    assert blk["pnl"]["net_pnl"] == pytest.approx(16.7 - 63.3)
    assert blk["pnl"]["win_rate"] == 0.5
    assert blk["pnl"]["profit_factor"] == pytest.approx(16.7 / 63.3)
    assert blk["daily_pnl"][SESSION] == pytest.approx(blk["pnl"]["net_pnl"])
    assert [t["decision_id"] for t in blk["trades"]] == ["d0", "d3"]


def test_risk_gate_rejected_always_zero():
    rep = _replay([_inf_row("d1")], [_out_row("d1")])
    for k in FKEYS:
        assert rep["arms"]["control"][k]["counts"]["risk_gate_rejected"] == 0


# --------------------------------------------------------------------------- #
# F. ev arms: scenarios, bs/crr, determinism
# --------------------------------------------------------------------------- #

EV_ARMS = {
    "black_scholes": {"rule": "ev_positive_after_costs",
                      "mark_model": "bs", "forecast_model": None},
    "crr": {"rule": "ev_positive_after_costs",
            "mark_model": "crr", "forecast_model": None},
}


def test_ev_arm_scenario_unavailable_on_missing_history():
    inf = [_inf_row("d1")]
    out = [_out_row("d1")]
    rep = _replay(inf, out, arms=EV_ARMS, underlying_obs={"SPY": []})
    for arm in EV_ARMS:
        for k in FKEYS:
            blk = rep["arms"][arm][k]
            assert blk["counts"]["scenario_unavailable"] == 1
            assert blk["abstain_reasons"] == {"insufficient_history": 1}
            assert sum(blk["counts"][c]
                       for c in et.TERMINAL_CATEGORIES) == 1


def test_ev_arms_run_and_land_in_exclusive_categories():
    inf = [_inf_row("d1"), _inf_row("d2", minute=5)]
    out = [_out_row("d1"), _out_row("d2")]
    rep = _replay(inf, out, arms=EV_ARMS)
    for arm in EV_ARMS:
        for k in FKEYS:
            c = rep["arms"][arm][k]["counts"]
            assert sum(c[cat] for cat in et.TERMINAL_CATEGORIES) == 2
            assert all(rep["arms"][arm][k]["identities"].values())
            # categories unreachable without a forecast model:
            assert c["forecast_refused"] == 0
            assert c["invalid_prediction"] == 0
            assert c["risk_gate_rejected"] == 0


def test_replay_deterministic():
    inf = [_inf_row("d1"), _inf_row("d2", minute=5, symbol=SYMBOL_P)]
    out = [_out_row("d1"), _out_row("d2")]
    arms = dict(CONTROL, **EV_ARMS)
    a = _replay(inf, out, arms=arms)
    b = _replay(inf, out, arms=arms)
    assert a == b


# --------------------------------------------------------------------------- #
# G. integrity fail-closed paths
# --------------------------------------------------------------------------- #

def test_duplicate_decision_ids_fail_closed():
    inf = [_inf_row("d1"), _inf_row("d1")]
    out = [_out_row("d1")]
    with pytest.raises(et.TournamentError, match="duplicate"):
        _replay(inf, out)


def test_id_set_divergence_fails_closed():
    with pytest.raises(et.TournamentError, match="diverge"):
        _replay([_inf_row("d1"), _inf_row("d2", minute=5)],
                [_out_row("d1")])


def test_contract_identity_mismatch_fails_closed():
    bad = dict(val.parse_occ_symbol(SYMBOL_C), strike=601.0)
    inf = [_inf_row("d1", contract=bad)]
    with pytest.raises(et.TournamentError, match="contract identity"):
        _replay(inf, [_out_row("d1")])


def test_unknown_session_fails_closed():
    inf = [_inf_row("d1", session="2026-11-12")]
    out = [_out_row("d1", session="2026-11-12")]
    with pytest.raises(et.TournamentError, match="session"):
        _replay(inf, out)


def test_naive_decision_at_fails_closed():
    row = _inf_row("d1")
    row["decision_at"] = "2026-11-10T15:00:00"      # naive
    with pytest.raises(et.TournamentError, match="naive"):
        _replay([row], [_out_row("d1")])


def test_invalid_frictions_fail_closed():
    inf = [_inf_row("d1")]
    out = [_out_row("d1")]
    with pytest.raises(et.TournamentError):
        _replay(inf, out, frictions=[])
    with pytest.raises(et.TournamentError):
        _replay(inf, out, frictions=[1.0, -1.0])
    with pytest.raises(et.TournamentError, match="collide"):
        _replay(inf, out, frictions=[1.0, 1.04])


def test_candidate_from_row_roundtrip():
    row = _inf_row("d1")
    cand = et.candidate_from_row(copy.deepcopy(row))
    assert cand.decision_id == "d1"
    assert cand.contract == val.parse_occ_symbol(SYMBOL_C)
    assert cand.quote == (pytest.approx(1.9), pytest.approx(2.1))
    assert cand.as_of.tzinfo is not None
