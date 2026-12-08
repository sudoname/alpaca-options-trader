"""Amendment v2 (IVRV_EXPERIMENT.md §5): experiment-owned condor builder.

Covers: strike-snap geometry, flag OFF preserving the v1 propose_spread path,
flag ON building the condor without touching propose_spread, provenance
stamping into the position AND the settled trade, validation (wide spread)
still rejecting, and the evidence gate's sample-clock restart (v1 exclusion).
No network, no credentials, simulation only.
"""

import json
import math
import os
from datetime import date, timedelta

from iv_rv_experiment import (
    BUILDER_EXPERIMENT,
    BUILDER_SMART_TRADER,
    IVRVConfig,
    build_paper_trader,
    propose_experiment_condor,
    scan_once,
    select_condor_strikes,
    settle_expired,
    summarize_results,
)
from spread_builder import IRON_CONDOR, NO_TRADE

TODAY = date(2026, 10, 6)
EXP = (TODAY + timedelta(days=7)).isoformat()
EXP_FAR = (TODAY + timedelta(days=35)).isoformat()

PUT_STRIKES = [90.0, 92.0, 95.0, 97.0, 100.0]
CALL_STRIKES = [100.0, 103.0, 105.0, 108.0, 110.0]

# Tight quotes for the four legs the builder should select at price=100,
# otm=3%, wing=5: lp 92 / sp 97 / sc 103 / lc 108.
QUOTES = {
    "SPY_P97": {"bid": 1.00, "ask": 1.10},
    "SPY_P92": {"bid": 0.40, "ask": 0.45},
    "SPY_C103": {"bid": 0.90, "ask": 1.00},
    "SPY_C108": {"bid": 0.30, "ask": 0.35},
    "SPY_C100": {"bid": 1.50, "ask": 1.60},
}


def make_cfg(tmp_path, enabled=True, own_builder=True, universe=("SPY",)):
    return IVRVConfig(
        enabled=enabled,
        min_iv_rv_ratio=1.25,
        rv_window=252,
        min_rv_obs=5,
        max_opens_per_run=3,
        min_oracle_score=0.0,
        universe=list(universe),
        scan_ledger=str(tmp_path / "ledger.jsonl"),
        positions_file=str(tmp_path / "pos.json"),
        trades_file=str(tmp_path / "trades.json"),
        own_builder=own_builder,
    )


class CondorStubTrader:
    """Duck-typed chain + quotes stub. Counts propose_spread delegations."""

    def __init__(self, price=100.0, iv=0.30, quotes=None, contracts=None):
        self._price = price
        self._iv = iv
        self._quotes = QUOTES if quotes is None else quotes
        self._contracts = contracts
        self.propose_spread_calls = 0

    def get_current_price(self, symbol):
        return self._price

    def get_option_contracts(self, symbol):
        if self._contracts is not None:
            return self._contracts
        rows = []
        for k in PUT_STRIKES:
            rows.append({"expiration_date": EXP, "type": "put",
                         "strike_price": str(k),
                         "symbol": f"{symbol}_P{int(k)}"})
        for k in CALL_STRIKES:
            rows.append({"expiration_date": EXP, "type": "call",
                         "strike_price": str(k),
                         "symbol": f"{symbol}_C{int(k)}"})
        # A later expiration with pathological strikes: selecting it would
        # break geometry, proving the builder uses the NEAREST expiry only.
        rows.append({"expiration_date": EXP_FAR, "type": "put",
                     "strike_price": "50", "symbol": f"{symbol}_FARP50"})
        rows.append({"expiration_date": EXP_FAR, "type": "call",
                     "strike_price": "150", "symbol": f"{symbol}_FARC150"})
        return rows

    def get_option_snapshot(self, occ_symbol):
        return {"iv": self._iv}

    def get_option_price(self, occ_symbol):
        return self._quotes.get(occ_symbol)

    def propose_spread(self, symbol):
        self.propose_spread_calls += 1
        raise AssertionError("v2 must not delegate to propose_spread")


def rich_closes(n=20):
    px = [100.0]
    for i in range(n):
        px.append(px[-1] * math.exp(0.01 if i % 2 == 0 else -0.01))
    return px


# --------------------------------------------------------------------------- #
# Pure strike selection
# --------------------------------------------------------------------------- #
class TestSelectCondorStrikes:
    def test_snaps_to_v1_geometry(self):
        got = select_condor_strikes(PUT_STRIKES, CALL_STRIKES, 100.0, 3.0, 5.0)
        assert got == (92.0, 97.0, 103.0, 108.0)

    def test_ordering_violation_returns_none(self):
        # Only one strike per side: lp == sp and lc == sc -> impossible.
        assert select_condor_strikes([97.0], [103.0], 100.0, 3.0, 5.0) is None

    def test_empty_or_bad_inputs(self):
        assert select_condor_strikes([], CALL_STRIKES, 100.0, 3.0, 5.0) is None
        assert select_condor_strikes(PUT_STRIKES, [], 100.0, 3.0, 5.0) is None
        assert select_condor_strikes(PUT_STRIKES, CALL_STRIKES, 0.0, 3, 5) is None

    def test_shorts_may_share_strike(self):
        # lp < sp <= sc < lc allows sp == sc (an iron fly at the shorts).
        got = select_condor_strikes([95.0, 100.0], [100.0, 105.0],
                                    100.0, 0.0, 5.0)
        assert got == (95.0, 100.0, 100.0, 105.0)


# --------------------------------------------------------------------------- #
# Builder (propose_experiment_condor)
# --------------------------------------------------------------------------- #
class TestProposeExperimentCondor:
    def test_builds_validated_condor_on_nearest_expiry(self, tmp_path):
        cfg = make_cfg(tmp_path)
        p = propose_experiment_condor(CondorStubTrader(), "SPY", 100.0, cfg)
        assert p.strategy_name == IRON_CONDOR
        assert len(p.legs) == 4
        assert all(l.expiration == EXP for l in p.legs)
        # net credit = (1.00-0.45) + (0.90-0.35) = 1.10; max loss (5-1.10)*100
        assert abs(p.net_credit_or_debit - 1.10) < 1e-9
        assert abs(p.max_loss - 390.0) < 1e-9
        assert p.is_credit and p.is_tradeable

    def test_no_chain_is_no_trade(self, tmp_path):
        cfg = make_cfg(tmp_path)
        trader = CondorStubTrader(contracts=[])
        p = propose_experiment_condor(trader, "SPY", 100.0, cfg)
        assert p.strategy_name == NO_TRADE and p.reason == "no_chain"

    def test_wide_leg_still_rejected_by_validation(self, tmp_path):
        cfg = make_cfg(tmp_path)
        quotes = dict(QUOTES)
        quotes["SPY_C108"] = {"bid": 0.10, "ask": 0.35}  # 71% wide
        p = propose_experiment_condor(
            CondorStubTrader(quotes=quotes), "SPY", 100.0, cfg)
        assert p.strategy_name == NO_TRADE
        assert "wide_spread" in p.reason


# --------------------------------------------------------------------------- #
# Scan integration + provenance
# --------------------------------------------------------------------------- #
class TestScanWithOwnBuilder:
    def test_flag_on_opens_condor_without_propose_spread(self, tmp_path):
        cfg = make_cfg(tmp_path)
        trader = CondorStubTrader()
        summary = scan_once(cfg, trader_factory=lambda s: trader,
                            closes_by_symbol={"SPY": rich_closes()},
                            today=TODAY)
        assert trader.propose_spread_calls == 0
        assert summary["opened"] == 1
        row = summary["rows"][0]
        assert row["strategy"] == IRON_CONDOR
        assert row["builder"] == BUILDER_EXPERIMENT
        # Conservative crossed entry mark: +0.45 +0.35 -1.00 -0.90 = -1.10
        assert abs(row["entry_mark"] - (-1.10)) < 1e-9

        pos = build_paper_trader(cfg).get_open_positions()[0]
        assert pos["builder"] == BUILDER_EXPERIMENT
        assert pos["dte"] == 7
        assert len(pos["legs"]) == 4

        with open(cfg.scan_ledger, encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        assert rows[0]["builder"] == BUILDER_EXPERIMENT

    def test_missing_leg_quote_fails_builder_not_entry(self, tmp_path):
        cfg = make_cfg(tmp_path)
        quotes = {k: v for k, v in QUOTES.items() if k != "SPY_P92"}
        trader = CondorStubTrader(quotes=quotes)
        summary = scan_once(cfg, trader_factory=lambda s: trader,
                            closes_by_symbol={"SPY": rich_closes()},
                            today=TODAY)
        assert summary["opened"] == 0
        row = summary["rows"][0]
        assert row["reason"].startswith("builder_no_trade")
        assert "missing_quote" in row["reason"]


def test_flag_off_preserves_v1_delegation(tmp_path):
    class V1Trader(CondorStubTrader):
        def propose_spread(self, symbol):
            self.propose_spread_calls += 1
            from spread_builder import SpreadLeg, SpreadProposal
            from spread_builder import BULLISH_PUT_CREDIT_SPREAD
            legs = [
                SpreadLeg("sell", "put", 100, bid=1.95, ask=2.05,
                          symbol="SPY_P100V1", expiration=EXP),
                SpreadLeg("buy", "put", 95, bid=1.20, ask=1.30,
                          symbol="SPY_P95V1", expiration=EXP),
            ]
            return SpreadProposal(
                strategy_name=BULLISH_PUT_CREDIT_SPREAD, symbol=symbol,
                legs=legs, net_credit_or_debit=0.75, max_profit=75.0,
                max_loss=425.0, oracle_score=80.0)

    cfg = make_cfg(tmp_path, own_builder=False)
    trader = V1Trader()
    summary = scan_once(cfg, trader_factory=lambda s: trader,
                        closes_by_symbol={"SPY": rich_closes()}, today=TODAY)
    assert trader.propose_spread_calls == 1
    assert summary["opened"] == 1
    assert summary["rows"][0]["builder"] == BUILDER_SMART_TRADER
    pos = build_paper_trader(cfg).get_open_positions()[0]
    assert pos["builder"] == BUILDER_SMART_TRADER


# --------------------------------------------------------------------------- #
# Provenance flows into settled trades; gate restarts the sample clock
# --------------------------------------------------------------------------- #
def test_builder_tag_flows_to_settled_trade(tmp_path):
    cfg = make_cfg(tmp_path)
    scan_once(cfg, trader_factory=lambda s: CondorStubTrader(),
              closes_by_symbol={"SPY": rich_closes()}, today=TODAY)
    summary = settle_expired(cfg, price_lookup=lambda s, d: 100.0,
                             today=TODAY + timedelta(days=8))
    assert summary["settled"] == 1
    trade = summary["trades"][0]
    assert trade["builder"] == BUILDER_EXPERIMENT
    # All four legs expire worthless at 100: pnl = (0 - (-1.10)) * 100.
    assert abs(trade["pnl"] - 110.0) < 1e-9


class TestGateSampleClockRestart:
    def _mixed_trades(self):
        v2 = [{"pnl": 10.0, "max_loss": 100.0, "legs": [{}, {}, {}, {}],
               "builder": BUILDER_EXPERIMENT}] * 3
        v1_tagged = [{"pnl": -50.0, "max_loss": 100.0, "legs": [{}, {}],
                      "builder": BUILDER_SMART_TRADER}]
        v1_legacy = [{"pnl": -50.0, "max_loss": 100.0, "legs": [{}, {}]}]
        return v2 + v1_tagged + v1_legacy

    def test_own_builder_scopes_gate_to_experiment_trades(self, tmp_path):
        cfg = make_cfg(tmp_path)
        cfg.fee_per_contract_side = 0.5
        build_paper_trader(cfg).save_trades(self._mixed_trades())
        s = summarize_results(cfg)
        assert s["builder_scope"] == BUILDER_EXPERIMENT
        assert s["n_settled"] == 3
        assert s["n_excluded_other_builder"] == 2
        # per trade: (10 - 4 legs * 2 sides * 0.5) / 100 = 0.06
        assert abs(s["mean_ret_per_maxloss"] - 0.06) < 1e-9
        assert s["gate_passed"] is False  # n < 40 regardless

    def test_flag_off_keeps_unfiltered_pre_v2_behavior(self, tmp_path):
        cfg = make_cfg(tmp_path, own_builder=False)
        cfg.fee_per_contract_side = 0.5
        build_paper_trader(cfg).save_trades(self._mixed_trades())
        s = summarize_results(cfg)
        assert s["builder_scope"] is None
        assert s["n_settled"] == 5
        assert s["n_excluded_other_builder"] == 0

    def test_explicit_builder_kwarg_overrides(self, tmp_path):
        cfg = make_cfg(tmp_path, own_builder=False)
        cfg.fee_per_contract_side = 0.5
        build_paper_trader(cfg).save_trades(self._mixed_trades())
        s = summarize_results(cfg, builder=BUILDER_SMART_TRADER)
        # Legacy rows without a tag count as v1 by definition.
        assert s["n_settled"] == 2
        assert s["n_excluded_other_builder"] == 3


# --------------------------------------------------------------------------- #
# Config defaults (flag OFF; geometry copied from v1)
# --------------------------------------------------------------------------- #
def test_v2_config_defaults_match_prereg(tmp_path):
    cfg = IVRVConfig()
    assert cfg.own_builder is False
    assert cfg.short_otm_pct == 3.0
    assert cfg.wing_width == 5.0
    assert cfg.max_loss_limit == 500.0
    assert cfg.max_leg_spread_pct == 15.0
    assert not os.path.exists(tmp_path / "pos.json")
