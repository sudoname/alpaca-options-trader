"""Tests for the pre-registered entry cost gate (COST_GATE_EXPERIMENT.md).

Pure-module tests: no broker, no I/O. Verifies the registered defaults,
flag-OFF passthrough, fail-closed two-sided-quote requirement, both spread
tiers, the size tier's fail-open/fail-closed behavior, and reason-token
formats (which feed last_block_reason for the blocked-decision path).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from entry_cost_gate import (
    GATE_PREFIX,
    CostGateConfig,
    evaluate_entry_cost_gate,
)

ON = CostGateConfig(enabled=True)


def q(bid=None, ask=None, bid_size=None, ask_size=None, **extra):
    quote = {"bid": bid, "ask": ask, "bid_size": bid_size,
             "ask_size": ask_size, "mid": None, "ts": None}
    quote.update(extra)
    return quote


class TestRegisteredDefaults:
    def test_defaults_match_prereg(self):
        cfg = CostGateConfig()
        assert cfg.enabled is False
        assert cfg.max_abs_spread == 0.10
        assert cfg.max_rel_spread_pct == 3.0
        assert cfg.min_top_size == 1
        assert cfg.require_size_data is False

    def test_gate_prefix_token(self):
        assert GATE_PREFIX == "cost_gate"


class TestFlagOff:
    def test_off_passes_valid_quote(self):
        assert evaluate_entry_cost_gate(q(bid=10.0, ask=10.05), CostGateConfig()) is None

    def test_off_passes_garbage(self):
        cfg = CostGateConfig()
        assert evaluate_entry_cost_gate(None, cfg) is None
        assert evaluate_entry_cost_gate({}, cfg) is None
        assert evaluate_entry_cost_gate(q(bid=5.0, ask=1.0), cfg) is None  # crossed
        assert evaluate_entry_cost_gate(q(bid=None, ask=None), cfg) is None

    def test_off_even_with_tight_thresholds(self):
        cfg = CostGateConfig(enabled=False, max_abs_spread=0.0,
                             max_rel_spread_pct=0.0, min_top_size=99,
                             require_size_data=True)
        assert evaluate_entry_cost_gate(q(bid=1.0, ask=9.0), cfg) is None


class TestTwoSidedQuoteFailClosed:
    def test_none_quote(self):
        assert evaluate_entry_cost_gate(None, ON) == "no_two_sided_quote"

    def test_empty_quote(self):
        assert evaluate_entry_cost_gate({}, ON) == "no_two_sided_quote"

    def test_missing_bid(self):
        assert evaluate_entry_cost_gate(q(ask=10.0), ON) == "no_two_sided_quote"

    def test_missing_ask(self):
        assert evaluate_entry_cost_gate(q(bid=10.0), ON) == "no_two_sided_quote"

    def test_zero_bid(self):
        assert evaluate_entry_cost_gate(q(bid=0.0, ask=10.0), ON) == "no_two_sided_quote"

    def test_negative_ask(self):
        assert evaluate_entry_cost_gate(q(bid=10.0, ask=-1.0), ON) == "no_two_sided_quote"

    def test_crossed_market(self):
        assert evaluate_entry_cost_gate(q(bid=10.10, ask=10.00), ON) == "no_two_sided_quote"

    def test_non_numeric(self):
        assert evaluate_entry_cost_gate(q(bid="n/a", ask=10.0), ON) == "no_two_sided_quote"

    def test_locked_market_passes(self):
        # bid == ask: spread 0, allowed (ask < bid is the crossed case)
        assert evaluate_entry_cost_gate(q(bid=10.0, ask=10.0, bid_size=1, ask_size=1), ON) is None


class TestAbsSpreadTier:
    def test_block_above_threshold(self):
        # max observed in the executed cohort was $0.17 — must block at $0.10
        reason = evaluate_entry_cost_gate(q(bid=12.00, ask=12.17, bid_size=1, ask_size=1), ON)
        assert reason == "abs_spread:0.17>0.10"

    def test_pass_exactly_at_threshold(self):
        # median cohort spread $0.08, boundary $0.10 must pass (<= semantics)
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.10, bid_size=1, ask_size=1), ON) is None

    def test_pass_below_threshold(self):
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=1, ask_size=1), ON) is None

    def test_custom_threshold(self):
        cfg = CostGateConfig(enabled=True, max_abs_spread=0.05)
        reason = evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=1, ask_size=1), cfg)
        assert reason == "abs_spread:0.08>0.05"


class TestRelSpreadTier:
    def test_low_premium_blocked_by_relative_belt(self):
        # spread $0.08 passes the $0.10 abs gate, but on a $0.99 mid that is
        # ~8.1% — exactly the low-premium case the relative belt is for.
        reason = evaluate_entry_cost_gate(q(bid=0.95, ask=1.03, bid_size=1, ask_size=1), ON)
        assert reason is not None and reason.startswith("rel_spread:")
        assert "8.1%" in reason and ">3.0%" in reason

    def test_high_premium_passes_relative(self):
        # cohort-typical: $0.08 on a $12 mid is ~0.7% — passes both tiers
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=1, ask_size=1), ON) is None

    def test_rel_boundary_passes(self):
        # mid = 2.00, spread = 0.06 → exactly 3.0% — must pass (<= semantics)
        assert evaluate_entry_cost_gate(q(bid=1.97, ask=2.03, bid_size=1, ask_size=1), ON) is None

    def test_abs_tier_checked_before_rel(self):
        # both violated → abs token reported (deterministic ordering)
        reason = evaluate_entry_cost_gate(q(bid=0.50, ask=1.00, bid_size=1, ask_size=1), ON)
        assert reason.startswith("abs_spread:")


class TestSizeTier:
    def test_fail_open_on_missing_sizes(self):
        # historical candidate extracts had no sizes — must not block by default
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08), ON) is None

    def test_fail_closed_when_required(self):
        cfg = CostGateConfig(enabled=True, require_size_data=True)
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08), cfg) == "missing_size_data"

    def test_thin_top_blocked(self):
        reason = evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=0, ask_size=5), ON)
        assert reason == "thin_top:0x5<1"

    def test_thin_ask_side_blocked(self):
        reason = evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=7, ask_size=0), ON)
        assert reason == "thin_top:7x0<1"

    def test_minimum_size_passes(self):
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=1, ask_size=1), ON) is None

    def test_tier_disabled_with_zero_min(self):
        cfg = CostGateConfig(enabled=True, min_top_size=0, require_size_data=True)
        # min_top_size=0 turns the whole tier off, even the require flag
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=0, ask_size=0), cfg) is None

    def test_higher_min_size(self):
        cfg = CostGateConfig(enabled=True, min_top_size=5)
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=5, ask_size=4), cfg) == "thin_top:5x4<5"
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=5, ask_size=5), cfg) is None

    def test_float_sizes_coerced(self):
        assert evaluate_entry_cost_gate(q(bid=12.00, ask=12.08, bid_size=2.0, ask_size=3.0), ON) is None


class TestExecutedCohortEligibility:
    """Registered throughput claim: a $0.08-spread high-premium quote (the
    cohort median shape) passes; a $0.17-spread quote (the cohort max) blocks."""

    def test_median_cohort_quote_passes(self):
        assert evaluate_entry_cost_gate(q(bid=8.50, ask=8.58), ON) is None

    def test_max_cohort_quote_blocks(self):
        assert evaluate_entry_cost_gate(q(bid=19.73, ask=19.90), ON) == "abs_spread:0.17>0.10"


class TestSmartTraderWiring:
    """Static checks that the smart_trader hook and config exist as registered,
    without importing the heavy module."""

    @staticmethod
    def _source():
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "smart_trader.py")
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()

    def test_smart_trader_parses(self):
        import ast
        ast.parse(self._source())

    def test_config_block_registered_env_names(self):
        src = self._source()
        for name in ("ENTRY_COST_GATE", "COST_GATE_MAX_ABS_SPREAD",
                     "COST_GATE_MAX_REL_SPREAD_PCT", "COST_GATE_MIN_TOP_SIZE",
                     "COST_GATE_REQUIRE_SIZE_DATA"):
            assert name in src, f"missing env wiring for {name}"
        assert "self.entry_cost_gate = CostGateConfig(" in src

    def test_hook_blocks_via_last_block_reason(self):
        src = self._source()
        assert "evaluate_entry_cost_gate(current_option_price" in src
        assert 'self.last_block_reason = f"{GATE_PREFIX}:{_gate_reason}"' in src
