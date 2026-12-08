"""Tests for the pre-registered selection-breadth constraint
(SELECTION_BREADTH_EXPERIMENT.md).

Covers: registered defaults, flag-OFF passthrough, window boundary
semantics, both tiers (symbol cap, side balance) with their tier-off
switches, reason-token formats, the §2 replay-consistency claim (12/21
pass under registered defaults — decision-time stream only, no outcomes),
scheduler state round-trip/pruning/fail-open behavior, and static wiring
checks on run_alpaca_intraday.py.
"""

import json
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from selection_breadth import (
    BREADTH_PREFIX,
    BreadthConfig,
    entries_in_window,
    evaluate_selection_breadth,
)

ON = BreadthConfig(enabled=True)
TODAY = date(2026, 12, 8)


def e(day, symbol="MSFT", side="put"):
    return {"day": day, "symbol": symbol, "side": side}


class TestRegisteredDefaults:
    def test_defaults_match_prereg(self):
        cfg = BreadthConfig()
        assert cfg.enabled is False
        assert cfg.window_days == 7
        assert cfg.max_per_symbol == 2
        assert cfg.max_side_fraction == 0.75
        assert cfg.side_min_sample == 10

    def test_prefix_token(self):
        assert BREADTH_PREFIX == "breadth"


class TestFlagOff:
    def test_off_passes_everything(self):
        cfg = BreadthConfig()
        recent = [e("2026-12-08")] * 50
        assert evaluate_selection_breadth("MSFT", "put", TODAY, recent, cfg) is None

    def test_off_even_with_tight_thresholds(self):
        cfg = BreadthConfig(enabled=False, max_per_symbol=1,
                            max_side_fraction=0.0, side_min_sample=1)
        assert evaluate_selection_breadth("MSFT", "put", TODAY,
                                          [e("2026-12-08")], cfg) is None


class TestWindow:
    def test_today_included(self):
        assert len(entries_in_window([e(TODAY.isoformat())], TODAY, 7)) == 1

    def test_exact_boundary_excluded(self):
        # (today - window, today]: day == today-7 falls OUT of a 7d window
        day = (TODAY - timedelta(days=7)).isoformat()
        assert entries_in_window([e(day)], TODAY, 7) == []

    def test_inside_boundary_included(self):
        day = (TODAY - timedelta(days=6)).isoformat()
        assert len(entries_in_window([e(day)], TODAY, 7)) == 1

    def test_future_dropped(self):
        day = (TODAY + timedelta(days=1)).isoformat()
        assert entries_in_window([e(day)], TODAY, 7) == []

    def test_unparseable_dropped(self):
        rows = [e(None), e("not-a-date"), e(20261208), {}]
        assert entries_in_window(rows, TODAY, 7) == []

    def test_date_objects_accepted(self):
        assert len(entries_in_window([e(TODAY)], TODAY, 7)) == 1

    def test_none_entries(self):
        assert entries_in_window(None, TODAY, 7) == []


class TestSymbolCap:
    def test_below_cap_passes(self):
        recent = [e("2026-12-07", "MSFT")]
        assert evaluate_selection_breadth("MSFT", "put", TODAY, recent, ON) is None

    def test_at_cap_blocks_with_token(self):
        recent = [e("2026-12-07", "MSFT"), e("2026-12-05", "MSFT")]
        reason = evaluate_selection_breadth("MSFT", "put", TODAY, recent, ON)
        assert reason == "symbol_cap:MSFT:2>=2/7d"

    def test_other_symbol_unaffected(self):
        recent = [e("2026-12-07", "MSFT"), e("2026-12-05", "MSFT")]
        assert evaluate_selection_breadth("QQQ", "put", TODAY, recent, ON) is None

    def test_old_entries_age_out(self):
        old = (TODAY - timedelta(days=8)).isoformat()
        recent = [e(old, "MSFT"), e(old, "MSFT"), e("2026-12-07", "MSFT")]
        assert evaluate_selection_breadth("MSFT", "put", TODAY, recent, ON) is None

    def test_tier_off_with_zero_cap(self):
        cfg = BreadthConfig(enabled=True, max_per_symbol=0)
        recent = [e("2026-12-07", "MSFT")] * 9  # also below side min sample
        assert evaluate_selection_breadth("MSFT", "put", TODAY, recent, cfg) is None


class TestSideBalance:
    def test_silent_below_min_sample(self):
        recent = [e("2026-12-07", f"S{i}", "put") for i in range(9)]
        assert evaluate_selection_breadth("QQQ", "put", TODAY, recent, ON) is None

    def test_blocks_at_min_sample_monoculture(self):
        # 10 puts in window -> prospective 11/11 = 1.00 > 0.75
        recent = [e("2026-12-07", f"S{i}", "put") for i in range(10)]
        reason = evaluate_selection_breadth("QQQ", "put", TODAY, recent, ON)
        assert reason == "side_balance:put:1.00>0.75"

    def test_opposite_side_passes(self):
        recent = [e("2026-12-07", f"S{i}", "put") for i in range(10)]
        assert evaluate_selection_breadth("QQQ", "call", TODAY, recent, ON) is None

    def test_prospective_math_boundary(self):
        # 8 put + 3 call in window (n=11): (8+1)/(11+1) = 0.75 exactly -> pass
        recent = ([e("2026-12-07", f"P{i}", "put") for i in range(8)]
                  + [e("2026-12-07", f"C{i}", "call") for i in range(3)])
        assert evaluate_selection_breadth("QQQ", "put", TODAY, recent, ON) is None
        # 9 put + 2 call (n=11): (9+1)/(11+1) = 0.83 -> block
        recent = ([e("2026-12-07", f"P{i}", "put") for i in range(9)]
                  + [e("2026-12-07", f"C{i}", "call") for i in range(2)])
        reason = evaluate_selection_breadth("QQQ", "put", TODAY, recent, ON)
        assert reason == "side_balance:put:0.83>0.75"

    def test_tier_off_with_zero_min_sample(self):
        cfg = BreadthConfig(enabled=True, side_min_sample=0)
        recent = [e("2026-12-07", f"S{i}", "put") for i in range(20)]
        assert evaluate_selection_breadth("QQQ", "put", TODAY, recent, cfg) is None


# Decision-time (day, symbol, side) stream from the executable cohort
# (execution_candidates.jsonl, n=21). No outcome columns — eligibility only.
COHORT = [
    ("2026-11-25", "NVDA", "put"), ("2026-11-25", "QQQ", "put"),
    ("2026-12-01", "MSFT", "put"), ("2026-12-01", "MSFT", "put"),
    ("2026-12-01", "MSFT", "put"), ("2026-12-02", "MSFT", "put"),
    ("2026-12-02", "MSFT", "put"), ("2026-12-03", "MSFT", "put"),
    ("2026-12-03", "MSFT", "put"), ("2026-12-03", "MSFT", "put"),
    ("2026-12-04", "NVDA", "put"), ("2026-12-04", "AMZN", "put"),
    ("2026-12-04", "AVGO", "put"), ("2026-12-04", "AVGO", "put"),
    ("2026-12-04", "GOOGL", "put"), ("2026-12-04", "ORCL", "put"),
    ("2026-12-07", "QQQ", "put"), ("2026-12-07", "QQQ", "put"),
    ("2026-12-07", "PLTR", "put"), ("2026-12-07", "QQQ", "put"),
    ("2026-12-07", "PLTR", "put"),
]


class TestReplayConsistency:
    """Reproduces the §2 registered claim: 12/21 pass, 7 symbol_cap +
    2 side_balance blocks, post-filter max symbol share 25%."""

    @staticmethod
    def _replay(cfg):
        allowed, blocks = [], []
        for day, sym, side in COHORT:
            r = evaluate_selection_breadth(sym, side, date.fromisoformat(day),
                                           allowed, cfg)
            if r is None:
                allowed.append({"day": day, "symbol": sym, "side": side})
            else:
                blocks.append(r)
        return allowed, blocks

    def test_registered_defaults_throughput(self):
        allowed, blocks = self._replay(ON)
        assert len(allowed) == 12 and len(blocks) == 9
        assert sum(1 for b in blocks if b.startswith("symbol_cap:")) == 7
        assert sum(1 for b in blocks if b.startswith("side_balance:")) == 2

    def test_post_filter_concentration(self):
        allowed, _ = self._replay(ON)
        counts = {}
        for a in allowed:
            counts[a["symbol"]] = counts.get(a["symbol"], 0) + 1
        assert max(counts.values()) / len(allowed) <= 0.25 + 1e-9
        assert counts["MSFT"] == 2  # 8 -> 2

    def test_flag_off_passes_all_21(self):
        allowed, blocks = self._replay(BreadthConfig())
        assert len(allowed) == 21 and blocks == []


class TestSchedulerState:
    """Behavioral checks of the scheduler's breadth state helpers using a
    bare instance (no broker, no __init__)."""

    @staticmethod
    def _sched(tmp_path, cfg=None):
        import run_alpaca_intraday as rai
        from types import SimpleNamespace
        s = rai.IntradayScheduler.__new__(rai.IntradayScheduler)
        s.cfg = SimpleNamespace(selection_breadth=cfg or ON)
        s.BREADTH_STATE_PATH = str(tmp_path / "breadth_entries.json")
        return s

    def test_missing_file_empty_state(self, tmp_path):
        s = self._sched(tmp_path)
        assert s._breadth_state() == {"entries": [], "blocks": []}

    def test_record_and_check_round_trip(self, tmp_path):
        s = self._sched(tmp_path)
        s._breadth_record("entry", "MSFT", "put")
        s._breadth_record("entry", "MSFT", "put")
        s._breadth_record("block", "MSFT", "put", reason="symbol_cap:x")
        state = s._breadth_state()
        assert len(state["entries"]) == 2
        assert len(state["blocks"]) == 1
        assert state["blocks"][0]["reason"] == "symbol_cap:x"
        reason = s._breadth_check("MSFT", "put")
        assert reason is not None and reason.startswith("symbol_cap:MSFT:")
        assert s._breadth_check("QQQ", "put") is None

    def test_flag_off_never_touches_file(self, tmp_path):
        s = self._sched(tmp_path, cfg=BreadthConfig())
        assert s._breadth_check("MSFT", "put") is None
        s._breadth_record("entry", "MSFT", "put")
        assert not os.path.exists(s.BREADTH_STATE_PATH)

    def test_prune_on_save(self, tmp_path):
        s = self._sched(tmp_path)
        old = (date.today() - timedelta(days=50)).isoformat()  # > 4*7 days
        with open(s.BREADTH_STATE_PATH, "w") as f:
            json.dump({"entries": [{"day": old, "symbol": "X", "side": "put"}],
                       "blocks": []}, f)
        s._breadth_record("entry", "MSFT", "put")
        state = s._breadth_state()
        assert [r["symbol"] for r in state["entries"]] == ["MSFT"]

    def test_fail_open_on_corrupt_file(self, tmp_path):
        s = self._sched(tmp_path)
        with open(s.BREADTH_STATE_PATH, "w") as f:
            f.write("{not json")
        assert s._breadth_check("MSFT", "put") is None  # corrupt -> empty -> pass
        s._breadth_record("entry", "MSFT", "put")       # must not raise
        assert len(s._breadth_state()["entries"]) == 1  # file repaired


class TestSchedulerWiring:
    """Static checks that the hook and config exist as registered."""

    @staticmethod
    def _source():
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "run_alpaca_intraday.py")
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()

    def test_config_block_registered_env_names(self):
        src = self._source()
        for name in ("SELECTION_BREADTH", "BREADTH_WINDOW_DAYS",
                     "BREADTH_MAX_PER_SYMBOL", "BREADTH_MAX_SIDE_FRACTION",
                     "BREADTH_SIDE_MIN_SAMPLE"):
            assert name in src, f"missing env wiring for {name}"
        assert "self.selection_breadth = BreadthConfig(" in src

    def test_entry_loop_hook(self):
        src = self._source()
        assert 'self._breadth_check(cand["sym"], cand["direction"])' in src
        assert "[BREADTH] {cand['sym']} blocked:" in src

    def test_entry_recorded_in_both_branches(self):
        src = self._source()
        assert src.count('self._breadth_record("entry", sym, direction)') == 2

    def test_state_path(self):
        assert 'BREADTH_STATE_PATH = "breadth_entries.json"' in self._source()
