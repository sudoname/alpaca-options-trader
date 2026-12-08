"""
Advanced Options Trading System with ML and Position Management
"""

import os
import sys
import json
import requests
from datetime import datetime, timedelta
import argparse
from typing import Dict, List, Optional, Tuple
import pickle
import math
import json_store

# Source tag stamped on scheduler-owned trades. Mirrors
# run_alpaca_intraday.SCHEDULER_SOURCE; duplicated here (not imported) to avoid
# a circular import between smart_trader and the scheduler.
SCHEDULER_SOURCE = "alpaca_scheduler"

class SmartOptionsTrader:
    def __init__(self, ticker: str = None, quantity: int = 1):
        self.load_credentials()
        self.base_url = "https://paper-api.alpaca.markets" if self.paper else "https://api.alpaca.markets"
        self.data_url = "https://data.alpaca.markets"
        self.headers = {
            'APCA-API-KEY-ID': self.api_key,
            'APCA-API-SECRET-KEY': self.secret_key
        }
        self.ticker = ticker
        self.quantity = quantity

        # Dynamic stop loss and take profit parameters are now loaded from .env in load_credentials()

        self.load_trading_history()
        self.load_ml_model()

        # RL advisory layer (shadow mode: observes & learns, never overrides)
        self.rl_advisor = None
        try:
            from rl_wrapper import RLAdvisor, rl_enabled
            if rl_enabled():
                self.rl_advisor = RLAdvisor(strat_name='smart_trader')
                print("[RL] Advisor active (shadow mode)")
        except Exception as e:
            print(f"[RL] Advisor unavailable: {e}")

        # Shadow recorder (additive, fail-open, behind SHADOW_RECORDER_ENABLED).
        # Records every decision+outcome under ONE decision_id with NET-of-cost
        # P/L; never changes what is traded. This is the fix for the dead RL
        # loop (gross P/L logged under mismatched keys that never fired).
        self.shadow_recorder = None
        self._episode_store = None
        try:
            from rl_wrapper import _env as _rl_env
            if _rl_env('SHADOW_RECORDER_ENABLED', 'false').lower() in ('1', 'true', 'yes', 'on'):
                from shadow_recorder import ShadowRecorder
                from episode_store import EpisodeStore
                from cost_model import CostModel, load_cost_config_from_env
                self._episode_store = EpisodeStore('episodes.db')
                # Net<=gross invariant guard for the recording path (default
                # OFF, resolved in load_credentials). When USE_NET_GROSS_CLAMP
                # is on, on_close re-anchors any row where a stale/one-sided
                # re-fetched exit quote inflated net above gross (the phantom-net
                # bug) to the gross-implied exit.
                _clamp_on = getattr(self, 'use_net_gross_clamp', False)
                self.shadow_recorder = ShadowRecorder(
                    self._episode_store,
                    CostModel(load_cost_config_from_env()),
                    advisor=self.rl_advisor,
                    strat_name='smart_trader',
                    clamp_net_to_gross=_clamp_on,
                    net_gross_eps=getattr(self, 'net_gross_eps', 5.0),
                )
                print(f"[SHADOW] Recorder active -> episodes.db "
                      f"(net<=gross clamp {'ON' if _clamp_on else 'off'})")
        except Exception as e:
            print(f"[SHADOW] Recorder unavailable: {e}")

        # Research decision ledger: immutable candidate snapshots + append-only
        # idempotent lifecycle events in research_ledger.db, linked by the SAME
        # decision_id as episodes.db. Flag-gated (ENABLE_DECISION_LEDGER, default
        # OFF -> self.research_capture stays None and nothing is touched) and
        # fail-open: a logging failure can never block an order, a risk check,
        # or position management.
        self.research_capture = None
        try:
            from research_capture import ResearchCapture
            _cap = ResearchCapture()
            if _cap.enabled:
                self.research_capture = _cap
                print("[LEDGER] Decision ledger active -> research_ledger.db")
        except Exception as e:
            print(f"[LEDGER] Decision ledger unavailable: {e}")

        # Risk engine: hard caps that live OUTSIDE the learner (per-trade budget,
        # daily loss, max concurrent, PDT, kill-switch). It is the last line of
        # capital protection and runs BEFORE every order is sent. Fail-closed: if
        # it can't be built, _risk_check blocks. Always on; not feature-flagged.
        self.risk_engine = None
        try:
            from risk_engine import RiskEngine, load_risk_limits_from_env
            self.risk_engine = RiskEngine(load_risk_limits_from_env())
            print("[RISK] Engine active (fail-closed hard caps)")
        except Exception as e:
            print(f"[RISK] Engine unavailable (trades will be blocked): {e}")

        # Sentiment (Fear & Greed) risk filter. Fail-open. Uses an Alpaca-backed
        # market data provider so the custom score (PRIMARY) can be computed here
        # too; falls back to CNN if Alpaca data is unavailable. Used to scale
        # position size in place_order_with_stops; never blocks/crashes a trade.
        self.sentiment_service = None
        try:
            from sentiment import SentimentService, AlpacaMarketDataProvider, SentimentConfig
            if SentimentConfig.from_env().enabled:
                feed = os.getenv('SENTIMENT_ALPACA_FEED', 'iex')
                provider = AlpacaMarketDataProvider(self.data_url, self.headers, feed=feed)
                self.sentiment_service = SentimentService(provider)
                print("[SENTIMENT] Fear & Greed filter active")
        except Exception as e:
            print(f"[SENTIMENT] Filter unavailable: {e}")

        # Per-ticker News signal. Fail-open. Fetches recent headlines from
        # Alpaca's news endpoint and scores them; used to (1) tilt call/put
        # direction, (2) nudge option ranking, and (3) gate/size entries.
        # Never blocks or crashes a trade on failure.
        # Human-readable cause of the most recent blocked/failed entry, set by
        # place_order_with_stops so callers (Telegram) can report the real reason.
        self.last_block_reason = None

        self.news_service = None
        try:
            from news import NewsService, NewsConfig
            if NewsConfig.from_env().enabled:
                self.news_service = NewsService(
                    NewsConfig.from_env(), self.data_url, self.headers
                )
                print("[NEWS] Headline signal active")
        except Exception as e:
            print(f"[NEWS] signal unavailable: {e}")

    def load_credentials(self):
        """Load API credentials and trading parameters.

        Config resolves shell env first, then ``.env``, then code defaults via the
        shared ``config_loader.ConfigLoader`` (Phase 4.5). ``env_vars`` keeps a
        dict-compatible ``.get(name, default)`` so every downstream lookup below is
        unchanged in form but now honors a shell ``KEY=... python ...`` override.
        """
        from config_loader import ConfigLoader
        env_vars = ConfigLoader()

        self.api_key = env_vars.get('ALPACA_API_KEY', '')
        self.secret_key = env_vars.get('ALPACA_SECRET_KEY', '')
        self.paper = env_vars.get('ALPACA_PAPER', 'true').lower() == 'true'

        # Budget per trade (dollars) from .env with default
        self.max_budget_per_trade = float(env_vars.get('MAX_BUDGET_PER_TRADE', '500'))

        # Liquidity gate: skip contracts whose bid/ask spread (as a % of ask)
        # exceeds this. Tighter = only liquid contracts pass.
        self.max_spread_pct = float(env_vars.get('MAX_SPREAD_PCT', '15'))

        # Confidence-based position sizing. Quantity is keyed off the directional
        # signal strength from determine_option_strategy (winning side's signal
        # count): strength >= very_high -> 3 contracts, >= high -> 2, else 1.
        self.conf_high_signals = int(env_vars.get('CONF_HIGH_SIGNALS', '2'))
        self.conf_very_high_signals = int(env_vars.get('CONF_VERY_HIGH_SIGNALS', '4'))
        # Updated by determine_option_strategy; read when sizing a confidence-based order.
        self.last_signal_strength = 0

        # Real option Greeks/IV from Alpaca snapshots. OFF by default so scoring
        # behavior is unchanged until an operator opts in via USE_REAL_GREEKS.
        # When on, select_best_option overrides the hardcoded Greek/IV fallbacks
        # with live snapshot values whenever they're present, and falls back to
        # the heuristic values for any field the snapshot is missing.
        self.use_real_greeks = str(
            env_vars.get('USE_REAL_GREEKS', 'false')
        ).strip().lower() in ('1', 'true', 'yes', 'on')

        # --- Phase 2: contract-selection refinements ----------------------- #
        # All sub-gates below are OFF by default; with their flags unset the
        # selection behaves exactly as before. Each can reject a contract (with
        # a logged reason) and/or nudge its score toward a preferred target.
        def _flag(name):
            return str(env_vars.get(name, 'false')).strip().lower() in (
                '1', 'true', 'yes', 'on')

        def _f2(name, default):
            try:
                return float(env_vars.get(name, str(default)))
            except (TypeError, ValueError):
                return default

        def _i2(name, default):
            try:
                return int(float(env_vars.get(name, str(default))))
            except (TypeError, ValueError):
                return default

        # Phase 1 research: candidate-group capture (observe-only, fail-open,
        # off the order path). When on, select_best_option records EVERY
        # contract it considered -- winner, scored losers, and skips -- so
        # ranking challengers can be replayed offline against the real
        # candidate set. OFF by default: selection behavior is unchanged.
        self.enable_group_capture = _flag('ENABLE_GROUP_CAPTURE')
        self.group_capture_max = _i2('GROUP_CAPTURE_MAX', 60)
        # Scan correlation id, set per scan by the scheduler before ranking.
        self.current_scan_id = None

        # 1) DTE targeting: prefer contracts near OPTION_TARGET_DTE, gate to the
        #    [OPTION_MIN_DTE, OPTION_MAX_DTE] window. Gated by USE_DTE_TARGETING.
        self.option_min_dte = _i2('OPTION_MIN_DTE', 30)
        self.option_max_dte = _i2('OPTION_MAX_DTE', 90)
        self.option_target_dte = _i2('OPTION_TARGET_DTE', 45)
        self.use_dte_targeting = _flag('USE_DTE_TARGETING')

        # 2) Delta targeting. Gated by USE_DELTA_TARGETING. With a REAL snapshot
        #    delta the gate is tight (OPTION_MAX_DELTA_DISTANCE). When only the
        #    heuristic (moneyness) delta is available it still gates, but on a
        #    wider band (distance * OPTION_FALLBACK_DELTA_SLACK) so far-OTM /
        #    deep-ITM contracts can't slip through ungated while the noisier
        #    proxy isn't over-trusted. Slack <= 0 disables fallback gating
        #    (legacy behavior: real-delta-only).
        self.option_target_call_delta = _f2('OPTION_TARGET_CALL_DELTA', 0.40)
        self.option_target_put_delta = _f2('OPTION_TARGET_PUT_DELTA', -0.40)
        self.option_max_delta_distance = _f2('OPTION_MAX_DELTA_DISTANCE', 0.20)
        self.option_fallback_delta_slack = _f2('OPTION_FALLBACK_DELTA_SLACK', 1.5)
        self.use_delta_targeting = _flag('USE_DELTA_TARGETING')

        # 3) Cost/EV gate: reject wide spreads and negative post-cost edge using
        #    cost_model.py. Gated by USE_COST_EV_GATE. MAX_OPTION_SPREAD_PCT is a
        #    FRACTION (0.15 = 15%); MIN_POST_COST_EDGE is in expectancy %-points.
        self.use_cost_ev_gate = _flag('USE_COST_EV_GATE')
        self.min_post_cost_edge = _f2('MIN_POST_COST_EDGE', 0.00)
        self.max_option_spread_pct = _f2('MAX_OPTION_SPREAD_PCT', 0.15)

        # 4) Option liquidity filter. Gated by USE_OPTION_LIQUIDITY_FILTER. When
        #    volume/OI are missing it FAILS OPEN unless REQUIRE_OPTION_LIQUIDITY_DATA.
        self.min_option_volume = _f2('MIN_OPTION_VOLUME', 0)
        self.min_option_open_interest = _f2('MIN_OPTION_OPEN_INTEREST', 0)
        self.use_option_liquidity_filter = _flag('USE_OPTION_LIQUIDITY_FILTER')
        self.require_option_liquidity_data = _flag('REQUIRE_OPTION_LIQUIDITY_DATA')

        # 5) Pre-registered entry cost gate (COST_GATE_EXPERIMENT.md): blocks
        #    an entry at the freshest quote when the quoted crossing cost is
        #    too expensive (dollar or relative spread) or top-of-book is too
        #    thin. OFF by default; thresholds registered from decision-time
        #    eligibility only — no outcome data consulted.
        from entry_cost_gate import CostGateConfig
        self.entry_cost_gate = CostGateConfig(
            enabled=_flag('ENTRY_COST_GATE'),
            max_abs_spread=_f2('COST_GATE_MAX_ABS_SPREAD', 0.10),
            max_rel_spread_pct=_f2('COST_GATE_MAX_REL_SPREAD_PCT', 3.0),
            min_top_size=_i2('COST_GATE_MIN_TOP_SIZE', 1),
            require_size_data=_flag('COST_GATE_REQUIRE_SIZE_DATA'),
        )

        # Net<=gross invariant guard for the shadow recorder's close path (OFF
        # by default). Enforces the identity net = gross - costs: any recorded
        # row whose net exceeds gross by more than NET_GROSS_EPS points is a
        # phantom from a stale/one-sided re-fetched exit quote and gets
        # re-anchored to the gross-implied exit. Consumed when the recorder is
        # constructed in __init__.
        self.use_net_gross_clamp = _flag('USE_NET_GROSS_CLAMP')
        self.net_gross_eps = _f2('NET_GROSS_EPS', 5.0)

        # Lazily-built cost model for the EV gate (fail-open if unavailable).
        self._phase2_cm = None

        # EV entry gate (opt-in via USE_EV_ENTRY_GATE). The Phase-2 cost-EV gate
        # only compares the +220% take target to ~8% round-trip cost (edge ~212%
        # always), so it never rejects on expected value. This gate instead uses
        # the frozen entry-time belief (entry_ev_stamp) computed PRE-ORDER, and
        # blocks entries whose ev_per_dollar_risk is below MIN_EV_PER_DOLLAR_RISK.
        # Default floor 0.0 -> rejects only negative-expectancy entries (the
        # historical ev/$risk <= 0 bucket won 0% / averaged -12%). Computed with
        # the SAME inputs as the recorded stamp so the floor maps directly onto
        # the recorded ev_per_dollar_risk distribution. Fail-open on any error.
        self.use_ev_entry_gate = _flag('USE_EV_ENTRY_GATE')
        self.min_ev_per_dollar_risk = _f2('MIN_EV_PER_DOLLAR_RISK', 0.0)

        # Profitability gate: hard filter for entry quality. This codifies the
        # realized edge from the trade ledger: weak signal + weak POP + low EV or
        # no Oracle agreement is rejected before submission. Default ON so the
        # rule set is enforced in the live path unless explicitly disabled.
        self.use_profitability_gate = str(
            env_vars.get('USE_PROFITABILITY_GATE', 'true')
        ).strip().lower() in ('1', 'true', 'yes', 'on')
        self.profitability_gate_dryrun = _flag('PROFITABILITY_GATE_DRYRUN')
        # Exception policy for the two ACTIVE entry gates (EV gate +
        # profitability gate). Legacy behavior was fail-OPEN: any exception
        # raised inside a gate was swallowed ("error (ignored)") and the entry
        # proceeded, so a broken validator silently disabled enforcement. New
        # default is fail-CLOSED for NEW ENTRIES only: an evaluation error
        # blocks the entry and is captured as '<gate>:evaluation_error'. Exit
        # management is untouched (the gates run only in the pre-submission
        # entry path). The legacy behavior remains available per gate via
        # PROFITABILITY_GATE_FAIL_OPEN=1 / EV_GATE_FAIL_OPEN=1.
        self.profitability_gate_fail_open = _flag('PROFITABILITY_GATE_FAIL_OPEN')
        self.ev_gate_fail_open = _flag('EV_GATE_FAIL_OPEN')
        self.profitability_gate_rules = {
            'min_signal_strength': _i2('PROFITABILITY_MIN_SIGNAL_STRENGTH', 4),
            'min_pop': _f2('PROFITABILITY_MIN_POP', 0.58),
            'require_positive_ev': True,
            'min_ev_per_dollar_risk': _f2('PROFITABILITY_MIN_EV_PER_DOLLAR_RISK', 0.008),
            'max_p_no_trade': _f2('PROFITABILITY_MAX_P_NO_TRADE', 0.25),
            'min_directional_agreement': _f2('PROFITABILITY_MIN_DIRECTIONAL_AGREEMENT', 0.55),
            'require_oracle_agreement': True,
        }
        # PoP recalibration into the gate (default OFF -> stamped PoP used
        # verbatim, legacy behavior). The realized ledger shows the model
        # overstates PoP by ~28pp. When USE_POP_RECAL_IN_GATE is on we correct
        # the stamped PoP DOWN before the min_pop bar, preferring a measured
        # bucket curve from pop_recal_shadow.jsonl and falling back to a flat
        # offset. Fail-open: any error leaves the gate at legacy behavior.
        self.use_pop_recal_in_gate = _flag('USE_POP_RECAL_IN_GATE')
        if self.use_pop_recal_in_gate:
            cal = self._load_pop_calibration(
                path=env_vars.get('POP_RECAL_SHADOW_JSONL',
                                  'pop_recal_shadow.jsonl'),
                min_bucket_trades=_i2('POP_RECAL_MIN_BUCKET_TRADES', 20),
                fallback_offset_pp=_f2('POP_CALIBRATION_OFFSET_PP', 28.0),
            )
            if cal:
                self.profitability_gate_rules['pop_calibration'] = cal
                print(f"[POP RECAL] gate calibration active: {cal}")

        # Session-bias rule into the gate (default OFF -> legacy behavior).
        # Measured from live decisions (session_signal_eval.py artifact): the
        # underlying's rest-of-session drift after a signal fires. Live data
        # shows CALL signals bleed -12.6bp rest-of-day (t=-4.1) while PUT
        # signals are flat. When USE_SESSION_BIAS_IN_GATE is on, a side with
        # significantly negative drift gets its ev_per_dollar_risk bar RAISED
        # by the implied premium drag (|bp|/1e4 * SESSION_BIAS_LEVERAGE).
        # Veto-only and fail-open: a missing/malformed artifact leaves the
        # gate at legacy behavior.
        self.use_session_bias_in_gate = _flag('USE_SESSION_BIAS_IN_GATE')
        if self.use_session_bias_in_gate:
            sb = self._load_session_bias(
                path=env_vars.get('SESSION_EVAL_JSON',
                                  'session_signal_eval_live.json'),
                leverage=_f2('SESSION_BIAS_LEVERAGE', 20.0),
                min_abs_t=_f2('SESSION_BIAS_MIN_T', 2.0),
            )
            if sb:
                self.profitability_gate_rules['session_bias'] = sb
                print(f"[SESSION BIAS] gate rule active: {sb}")

        # Orderbook-imbalance veto control (legacy behavior = veto active
        # whenever imbalance data is present: |imbalance| < 0.05 blocks the
        # trade). USE_ORDERBOOK_VETO=false makes that rule OBSERVE-ONLY, and
        # ENABLE_ORDERBOOK_SHADOW=1 appends every observed book + gate verdict
        # to orderbook_shadow.jsonl so the (unmeasured) 0.05 threshold can be
        # evaluated against realized outcomes BEFORE it is allowed to veto.
        # Both unset -> behavior byte-identical to before.
        self.profitability_gate_rules['orderbook_veto'] = str(
            env_vars.get('USE_ORDERBOOK_VETO', 'true')
        ).strip().lower() in ('1', 'true', 'yes', 'on')
        self.enable_orderbook_shadow = _flag('ENABLE_ORDERBOOK_SHADOW')
        if not self.profitability_gate_rules['orderbook_veto']:
            print("[OB SHADOW] orderbook veto observe-only "
                  f"(shadow={'on' if self.enable_orderbook_shadow else 'off'})")

        # --- Phase 3: direction quality + sizing safety -------------------- #
        # All OFF by default so default behavior is byte-for-byte unchanged.
        #  * USE_SKIP_ON_WEAK_SIGNAL: when on, determine_option_strategy may
        #    return 'skip' (NO_TRADE) instead of a low-conviction default CALL,
        #    either because the bull/bear tallies are tied (no edge) or because
        #    fewer than MIN_DIRECTION_SIGNALS total signals fired.
        #  * USE_NORMALIZED_CONFIDENCE: when on, the conviction used for sizing
        #    folds in signal margin + total + agreement so a pile of weak or
        #    duplicated signals can't inflate size; a collapsed (0) confidence
        #    sizes to 0 contracts (skip). It never *increases* size vs. before.
        self.use_skip_on_weak_signal = _flag('USE_SKIP_ON_WEAK_SIGNAL')
        self.min_direction_signals = _i2('MIN_DIRECTION_SIGNALS', 2)
        self.use_normalized_confidence = _flag('USE_NORMALIZED_CONFIDENCE')

        # Phase C (Oracle 2.1): chase/extension guard + repricing tilt. Both
        # default OFF -> the diagnostics are always computed and logged/stamped
        # but never alter conviction, so trade behavior is byte-identical until
        # explicitly enabled. When on they only ADJUST the conviction that feeds
        # sizing; they never flip direction and are never a standalone trigger.
        self.enable_extension_guard = _flag('ENABLE_EXTENSION_GUARD')
        self.extension_chase_ratio = _f2('EXTENSION_CHASE_RATIO', 2.0)
        self.extension_conv_penalty = _i2('EXTENSION_CONV_PENALTY', 1)
        self.enable_repricing_tilt = _flag('ENABLE_REPRICING_TILT')
        self.repricing_conv_bonus = _i2('REPRICING_CONV_BONUS', 1)
        self.last_extension = None
        self.last_repricing = None

        # Phase D (Oracle 2.1): conviction-based sizing. Default OFF -> the
        # folded conviction score is always computed and logged/stamped but the
        # position is still sized by the legacy signal-count step function, so
        # trade behavior is byte-identical until explicitly enabled. When on,
        # position size comes from the conviction ladder (oracle/conviction.py)
        # instead of _confidence_to_quantity. It never flips direction and is
        # never a standalone trigger. EXTENSION_PENALTY/REPRICING_BONUS reuse the
        # Phase C chase/pullback diagnostics as multiplicative modifiers.
        self.enable_conviction_sizing = _flag('ENABLE_CONVICTION_SIZING')
        self.conviction_extension_penalty = _f2(
            'CONVICTION_EXTENSION_PENALTY', 0.15)
        self.conviction_repricing_bonus = _f2(
            'CONVICTION_REPRICING_BONUS', 0.10)
        self.conviction_skip_below = _f2('CONVICTION_SKIP_BELOW', 0.0)
        self.last_conviction = None

        # Phase E (Oracle 2.1): strategy-mode profile (intraday vs swing). The
        # resolved mode LABEL is always threaded into the thesis so the shadow
        # learning slate records the decay horizon that matches the style in
        # force. ORACLE_MODE defaults to 'intraday', which equals the existing
        # hardcoded thesis default, so the thesis record is byte-identical unless
        # overridden. The DTE-window override is a SEPARATE opt-in
        # (USE_ORACLE_MODE_DTE, default OFF): when on, the contract-selection
        # window is taken from oracle/mode.py's profile instead of the
        # OPTION_MIN/TARGET/MAX_DTE values. Mode never computes direction and is
        # never a standalone trigger.
        try:
            from oracle.mode import resolve_mode
            self.oracle_mode = resolve_mode(env_vars.get('ORACLE_MODE'))
        except Exception:
            self.oracle_mode = 'intraday'
        self.use_oracle_mode_dte = _flag('USE_ORACLE_MODE_DTE')
        if self.use_oracle_mode_dte:
            try:
                from oracle.mode import mode_profile
                _prof = mode_profile(self.oracle_mode)
                self.option_min_dte = int(_prof['min_dte'])
                self.option_target_dte = int(_prof['target_dte'])
                self.option_max_dte = int(_prof['max_dte'])
                self.use_dte_targeting = True
            except Exception as _e:
                print(f"[ORACLE] mode DTE override failed (ignored): {_e}")

        # Phase F (Oracle 2.1): thesis-decay exits. Default OFF -> the decay
        # signal is never consulted and monitoring is byte-identical. When on,
        # the monitor may close an OPEN position once its frozen entry thesis
        # has decayed: either the underlying moved a full adverse sigma against
        # the trade (invalidation) or the position was held past its decay
        # horizon (stale). It runs AFTER hard stops / take-profit / trailing, so
        # those keep priority; it never opens/sizes/prices a trade or flips
        # direction. THESIS_DECAY_GRACE_DAYS adds slack before the horizon fires.
        self.use_thesis_decay_exit = _flag('USE_THESIS_DECAY_EXIT')
        self.thesis_decay_grace_days = _f2('THESIS_DECAY_GRACE_DAYS', 0.0)

        # --- Oracle 2.1 signal-engine enrichment (5 features) -------------- #
        # Every flag below is OFF by default and fail-open: with all of them
        # unset the Oracle ctx, agent slate, probabilities and trade path are
        # byte-identical to today (regression-guarded by each module's
        # _self_test). Each feature only adds an optional ctx key or a neutral-
        # unless-populated agent; the trade gate is veto-only and additive.
        #  * USE_MODE_AWARE_TREND: derive trend/momentum on the horizon matching
        #    the resolved ORACLE_MODE (intraday -> short/intraday span) instead
        #    of the fixed 3-5 daily-bar lookback, fixing the "up trend on a down
        #    weekly tape" horizon mismatch.
        #  * USE_INTRADAY_FEATURES: fold opening-range / gap / VWAP / 1-5m
        #    momentum into the ctx (intraday mode only).
        #  * USE_ORDERBOOK_IMBALANCE: add Robinhood price-book order-flow
        #    imbalance to the ctx (intraday mode only; hard fail-open to absent).
        #  * USE_LEVEL_RECLAIM: add the 10/20-SMA + prior-day H/L + VWAP
        #    reclaim/loss directional signal.
        #  * USE_OPTIONS_FLOW / USE_DEALER_GAMMA: add call/put skew, unusual
        #    volume, IV term structure and dealer gamma (GEX) positioning.
        #  * USE_ORACLE_PROB_RECORDER: append every head prediction (including
        #    no-trades) to oracle_prob_predictions.jsonl for later calibration.
        #  * USE_EXPECTED_MOVE_COHERENCE: link p_no_trade to the IV-implied
        #    expected move so a big implied move can't sit next to ~99% no-trade.
        #  * USE_ORACLE_TRADE_GATE: promote the (previously shadow-only) head to
        #    a veto-only entry gate. ORACLE_GATE_DRYRUN logs would-block without
        #    acting. Both OFF -> the head stays shadow, trade path unchanged.
        self.use_mode_aware_trend = _flag('USE_MODE_AWARE_TREND')
        self.use_intraday_features = _flag('USE_INTRADAY_FEATURES')
        self.use_orderbook_imbalance = _flag('USE_ORDERBOOK_IMBALANCE')
        self.use_level_reclaim = _flag('USE_LEVEL_RECLAIM')
        self.use_options_flow = _flag('USE_OPTIONS_FLOW')
        self.use_dealer_gamma = _flag('USE_DEALER_GAMMA')
        self.use_oracle_prob_recorder = _flag('USE_ORACLE_PROB_RECORDER')
        self.use_expected_move_coherence = _flag('USE_EXPECTED_MOVE_COHERENCE')
        self.use_oracle_trade_gate = _flag('USE_ORACLE_TRADE_GATE')
        self.oracle_gate_dryrun = _flag('ORACLE_GATE_DRYRUN')
        # Tunables (only consulted when the matching feature is enabled).
        self.oracle_em_ref_pct = _f2('ORACLE_EM_REF_PCT', 3.0)
        self.oracle_max_no_trade = _f2('ORACLE_MAX_NO_TRADE', 0.85)
        self.oracle_min_agreement = _f2('ORACLE_MIN_AGREEMENT', 0.0)
        self.oracle_min_directional = _f2('ORACLE_MIN_DIRECTIONAL', 0.0)

        # --- Oracle 3.0 Phase 1: adversarial thesis + executable EV -------- #
        # All OFF by default (EXECUTABLE_EV_SHADOW_MODE ON) so the decision path
        # is byte-identical when disabled. Every wire below is shadow-first and
        # fail-open: on any error, or with the flag OFF, the trade path is
        # unchanged.
        #  * ENABLE_ADVERSARIAL_THESIS: build bull/bear/no-trade theses over the
        #    same evidence and run a bounded skeptic that may only RAISE
        #    p_no_trade (capped by THESIS_MAX_NO_TRADE_BOOST); never flips
        #    direction, never bypasses risk. Shadow-stamped for now.
        #  * ADVERSARIAL_THESIS_GATING (Phase 2 Upgrade E): promote the skeptic
        #    from shadow to gate-feeding. When ON (and ENABLE_ADVERSARIAL_THESIS
        #    ON) the review's adjusted probability replaces the raw head prob fed
        #    to the Oracle trade gate, so a raised p_no_trade can VETO an entry.
        #    Still veto-only (gate never sizes/flips). OFF -> byte-identical.
        #  * ENABLE_SEMANTIC_TRADE_MEMORY: append a context-only postmortem on
        #    close; retrieval never overrides a rule.
        #  * ENABLE_EXECUTABLE_EV: compute executable (post-friction) EV after
        #    the existing EV gate. EXECUTABLE_EV_SHADOW_MODE (default ON) only
        #    logs 'would-reject'; OFF makes it a veto-only gate before the risk
        #    engine (never overrides hard risk).
        #  * ENABLE_FILL_MODEL: use the fill model for executable-EV frictions.
        self.enable_adversarial_thesis = _flag('ENABLE_ADVERSARIAL_THESIS')
        self.adversarial_thesis_gating = _flag('ADVERSARIAL_THESIS_GATING')
        self.enable_semantic_trade_memory = _flag('ENABLE_SEMANTIC_TRADE_MEMORY')
        self.thesis_max_no_trade_boost = _f2('THESIS_MAX_NO_TRADE_BOOST', 0.10)
        self.enable_executable_ev = _flag('ENABLE_EXECUTABLE_EV')
        self.enable_fill_model = _flag('ENABLE_FILL_MODEL')
        # Shadow mode defaults ON (log-only) even when ENABLE_EXECUTABLE_EV is set.
        self.executable_ev_shadow_mode = str(
            env_vars.get('EXECUTABLE_EV_SHADOW_MODE', 'true')
        ).strip().lower() in ('1', 'true', 'yes', 'on')

        # --- 5-day put max-hold stop: live SHADOW observer ----------------- #
        # Forward-test of the ~5-day put time-stop the realized-episode study
        # flagged. Pure observer: when ON it records the ACTUAL option mark at
        # the N-day boundary for open PUTs (the mid-hold datum episodes.db never
        # had) so the counterfactual becomes measured, not assumed. It NEVER
        # exits/sizes/alters a trade; OFF -> the monitor is byte-identical.
        self.enable_put_time_stop_shadow = _flag('ENABLE_PUT_TIME_STOP_SHADOW')
        self.put_time_stop_days = _i2('PUT_TIME_STOP_DAYS', 5)

        # --- Entry-remediation SHADOW observers ---------------------------- #
        # Two record-only observers targeting the two entry-side leaks the daily
        # report exposed. Both are pure: when ON they append a JSONL line per
        # decision; they NEVER block, size or alter a trade. OFF -> the entry
        # path is byte-identical.
        #   friction gate — compares a candidate's expected edge to the MEASURED
        #     per-name round-trip friction floor (spread + 2x slippage from
        #     closed episodes) and records would_block / would_pass.
        #   PoP recal     — maps the raw stamped PoP through pop_calibration's
        #     measured bucket curve and records the corrected_pop the scorer
        #     WOULD have used (the model runs ~26pp overconfident).
        self.enable_friction_gate_shadow = _flag('ENABLE_FRICTION_GATE_SHADOW')
        self.enable_pop_recal_shadow = _flag('ENABLE_POP_RECAL_SHADOW')
        # Lazily-built, cached-per-cycle measured inputs (None until first use).
        self._friction_name_lookup = None
        self._pop_correction_map = None

        # Set by determine_option_strategy when it returns 'skip'; surfaced by
        # the scheduler and Telegram so the operator sees *why* nothing traded.
        self.last_skip_reason = None

        # Directional-signal trigger thresholds (env-tunable). Defaults equal the
        # historical hardcoded values so behavior is unchanged unless overridden.
        # These set how big a move must be to register a vote in
        # determine_option_strategy; lowering them widens entry breadth on calm
        # days (most large-caps sit in the +/-0.5-1.5% band that fired ZERO
        # signals -> below_min_signals SKIP). The contract-level delta + EV gates
        # provide the quality filter downstream.
        #   momentum: |mom| > moderate -> +1 vote, > strong -> +2 votes
        #   trend:    |3-day| > short_trend, |5-day| > medium_trend -> +1 each
        self.signal_momentum_moderate = _f2('SIGNAL_MOMENTUM_MODERATE', 0.01)
        self.signal_momentum_strong = _f2('SIGNAL_MOMENTUM_STRONG', 0.03)
        self.signal_short_trend = _f2('SIGNAL_SHORT_TREND', 0.02)
        self.signal_medium_trend = _f2('SIGNAL_MEDIUM_TREND', 0.03)

        # --- Phase 4: portfolio-level options risk controls ---------------- #
        # All OFF by default so default behavior is byte-for-byte unchanged.
        #  * USE_PORTFOLIO_GREEK_LIMITS: when on, an aggregate-exposure gate runs
        #    before the per-trade risk engine and blocks an entry that would push
        #    the book past a delta/vega/theta/same-direction/per-underlying cap.
        #    Greeks come from real Alpaca snapshots when available, else from the
        #    same heuristic fallbacks select_best_option uses. Limits live in
        #    portfolio_risk.PortfolioLimits (loaded from .env).
        #  * USE_REALIZED_PNL_KILLSWITCH: when on, the kill-switch / daily-loss
        #    inputs use *realized* dollar P/L for today (RealizedPnLTracker) instead
        #    of equity-minus-last_equity, so a transient unrealized drawdown on open
        #    options can no longer trip the switch. Resets daily by construction.
        self.portfolio_limits = None
        try:
            from portfolio_risk import load_portfolio_limits_from_env
            self.portfolio_limits = load_portfolio_limits_from_env()
            if self.portfolio_limits.enabled:
                print("[PORTFOLIO] Aggregate greek limits active")
        except Exception as e:
            print(f"[PORTFOLIO] limits unavailable: {e}")
        self.use_portfolio_greek_limits = bool(
            self.portfolio_limits and self.portfolio_limits.enabled)
        # When the greek gate is enabled, PORTFOLIO_GREEK_STRICT decides what a
        # *computation error* (missing greeks, snapshot/network hiccup) does:
        #   OFF (default): fail OPEN — log loudly, allow the trade (legacy).
        #   ON           : fail CLOSED — block the trade, because a safety gate
        #                  that can't evaluate is no safety at all.
        self.portfolio_greek_strict = _flag('PORTFOLIO_GREEK_STRICT')
        self.use_realized_pnl_killswitch = _flag('USE_REALIZED_PNL_KILLSWITCH')

        # Low-IV regime filter (opt-in, fail-open, advisory): on a calm/low
        # realized-vol underlying, throttle NEW long-premium entries — shrink
        # the per-underlying cap (fewer concurrent positions) and scale order
        # size down (floored at 1). Existing positions/exits are untouched.
        self.use_low_iv_filter = _flag('USE_LOW_IV_REGIME_FILTER')
        self.low_iv_vol_threshold = _f2('LOW_IV_VOL_THRESHOLD', 0.15)
        self.low_iv_size_factor = _f2('LOW_IV_SIZE_FACTOR', 0.5)
        self.low_iv_cap_delta = _i2('LOW_IV_CAP_DELTA', 1)

        # Cap-skip counterfactual capture (opt-in, fail-open, advisory): when the
        # per-underlying capacity gate blocks a 2nd+ entry, record the contract we
        # would have bought (+ entry ask) as a SKIP episode tagged 'cap-skip-cf'
        # so capskip_cf can reprice it at EOD and measure the throttle's edge.
        # Never blocks or alters an order. Default off -> byte-identical behavior.
        self.record_capskip_cf = _flag('RECORD_CAPSKIP_CF')

        # Load profit/loss thresholds from .env with defaults.
        # MAX_STOP_LOSS default 0.25 -> 0.15 (2026-12): post-fix episodes still
        # realized -20.8% avg under the 0.25 clamp; the production .env has run
        # 0.15 and December stops median -15.1%, right at the cap.
        self.base_stop_loss = float(env_vars.get('BASE_STOP_LOSS', '0.10'))
        self.base_take_profit = float(env_vars.get('BASE_TAKE_PROFIT', '0.20'))
        self.max_stop_loss = float(env_vars.get('MAX_STOP_LOSS', '0.15'))
        self.max_take_profit = float(env_vars.get('MAX_TAKE_PROFIT', '0.50'))
        self.trailing_stop_distance = float(env_vars.get('TRAILING_STOP_DISTANCE', '0.05'))
        # Trailing stop arms only after this much profit (fraction of entry).
        # 0 = legacy: any tick above entry arms it, which converts long-barrier
        # trades into ~-trailing_distance scratches on the first wobble.
        # Default 0 -> 0.15 (2026-12) to match the production .env: the trade
        # must earn +15% before trailing protection caps it.
        self.trailing_arm_profit_pct = float(
            env_vars.get('TRAILING_ARM_PROFIT_PCT', '0.15'))
        # Signal-based exits (momentum reversal / vol spike / regime change /
        # profit giveback / pullback-from-high) in should_exit_dynamically.
        # Disable (=0) to let positions run their stop/target race.
        self.signal_exits_enabled = str(
            env_vars.get('SIGNAL_EXITS_ENABLED', 'true')
        ).strip().lower() in ('1', 'true', 'yes', 'on')

        # Operational safety controls (duplicate guard / stale-quote / fill readback).
        self.quote_max_age_sec = float(env_vars.get('QUOTE_MAX_AGE_SEC', '30'))
        self.fill_wait_sec = float(env_vars.get('FILL_WAIT_SEC', '5'))
        self.fill_poll_sec = float(env_vars.get('FILL_POLL_SEC', '0.5'))

        # Roll-on-profit: when a winner reaches ROLL_TRIGGER_PCT (default
        # MAX_TAKE_PROFIT), close it and re-enter a cheaper, further-OTM contract
        # on the same underlying/direction to lock gains while staying in the
        # trade. Disabled by default so existing behavior is unchanged.
        self.roll_enabled = str(
            env_vars.get('ROLL_ENABLED', 'false')
        ).strip().lower() in ('1', 'true', 'yes', 'on')
        # Trigger as a P/L percentage (e.g. 500 = +500%). Defaults to the
        # max_take_profit clamp expressed in percent.
        self.roll_trigger_pct = float(
            env_vars.get('ROLL_TRIGGER_PCT', self.max_take_profit * 100)
        )
        # How far out-of-the-money the re-entry strike must be (fraction of the
        # underlying price). 0.05 = at least 5% OTM.
        self.roll_otm_pct = float(env_vars.get('ROLL_OTM_PCT', '0.05'))
        # Upper bound on OTM distance so the roll doesn't buy a worthless lotto.
        self.roll_max_otm_pct = float(env_vars.get('ROLL_MAX_OTM_PCT', '0.20'))

        # --- Stop-loss overshoot controls --------------------------------- #
        # The dynamic_stop_loss bucket realizes ~-69% vs the ~configured stop
        # because (a) the stop is measured off the MARK but the position can only
        # be sold at the BID (mark sits above bid -> breach hides until the next
        # 5-min poll), and (b) the exit is a plain market order that sweeps to the
        # bid or worse. Both fixes are flag-gated and fail-open: off -> byte-
        # identical legacy behavior.
        #
        # USE_BID_TRIGGERED_STOPS: also test the stop against the realizable live
        # BID so it fires on true exit value and earlier. Only ADDS a stop exit;
        # never suppresses an existing mark-based exit. Missing quote -> falls
        # through to the existing mark path.
        # Default ON since 2026-12: live since 2026-07-26 on the paper account;
        # stop-bucket realized avg improved -70.1% -> -20.8% with the trailing
        # control staying green. Set the env var to 0/false to disable.
        self.use_bid_triggered_stops = str(env_vars.get(
            'USE_BID_TRIGGERED_STOPS', 'true')).strip().lower() in (
            '1', 'true', 'yes', 'on')
        # USE_LIMIT_EXITS: close positions with a marketable-limit sell at
        # bid*(1 - LIMIT_EXIT_SLIP_PCT) instead of a plain market sell, so a
        # stopped-out exit fills at the bid in normal conditions but can't sweep
        # the book to an arbitrarily bad fill. Missing bid -> market fallback.
        # Default ON since 2026-12 (same evidence window as above).
        self.use_limit_exits = str(env_vars.get(
            'USE_LIMIT_EXITS', 'true')).strip().lower() in (
            '1', 'true', 'yes', 'on')
        # How far THROUGH the bid the marketable limit is placed (fraction of
        # bid). Aggressive enough to fill at the bid normally; caps tail slippage.
        self.limit_exit_slip_pct = _f2('LIMIT_EXIT_SLIP_PCT', 0.03)

        # --- Startup mode banner (Phase 4.5) ------------------------------ #
        # One line summarizing every Oracle mode flag so the operator can see at
        # a glance which optional gates are active for this process. Purely a log
        # line — it reads already-resolved flags and changes no behavior.
        try:
            _mode_flags = {
                'USE_REAL_GREEKS': self.use_real_greeks,
                'USE_DTE_TARGETING': self.use_dte_targeting,
                'USE_DELTA_TARGETING': self.use_delta_targeting,
                'USE_COST_EV_GATE': self.use_cost_ev_gate,
                'USE_OPTION_LIQUIDITY_FILTER': self.use_option_liquidity_filter,
                'USE_SKIP_ON_WEAK_SIGNAL': self.use_skip_on_weak_signal,
                'USE_NORMALIZED_CONFIDENCE': self.use_normalized_confidence,
                'USE_PORTFOLIO_GREEK_LIMITS': self.use_portfolio_greek_limits,
                'USE_REALIZED_PNL_KILLSWITCH': self.use_realized_pnl_killswitch,
                'USE_LOW_IV_REGIME_FILTER': self.use_low_iv_filter,
                'RECORD_CAPSKIP_CF': self.record_capskip_cf,
                'USE_BID_TRIGGERED_STOPS': self.use_bid_triggered_stops,
                'USE_LIMIT_EXITS': self.use_limit_exits,
                'USE_NET_GROSS_CLAMP': self.use_net_gross_clamp,
                'ENABLE_EXTENSION_GUARD': self.enable_extension_guard,
                'ENABLE_REPRICING_TILT': self.enable_repricing_tilt,
                'ENABLE_CONVICTION_SIZING': self.enable_conviction_sizing,
                'USE_ORACLE_MODE_DTE': self.use_oracle_mode_dte,
                'USE_THESIS_DECAY_EXIT': self.use_thesis_decay_exit,
                'USE_MODE_AWARE_TREND': self.use_mode_aware_trend,
                'USE_INTRADAY_FEATURES': self.use_intraday_features,
                'USE_ORDERBOOK_IMBALANCE': self.use_orderbook_imbalance,
                'USE_LEVEL_RECLAIM': self.use_level_reclaim,
                'USE_OPTIONS_FLOW': self.use_options_flow,
                'USE_DEALER_GAMMA': self.use_dealer_gamma,
                'USE_ORACLE_PROB_RECORDER': self.use_oracle_prob_recorder,
                'USE_EXPECTED_MOVE_COHERENCE': self.use_expected_move_coherence,
                'USE_ORACLE_TRADE_GATE': self.use_oracle_trade_gate,
                'ORACLE_GATE_DRYRUN': self.oracle_gate_dryrun,
                'ENABLE_PUT_TIME_STOP_SHADOW': self.enable_put_time_stop_shadow,
                'ENABLE_FRICTION_GATE_SHADOW': self.enable_friction_gate_shadow,
                'ENABLE_POP_RECAL_SHADOW': self.enable_pop_recal_shadow,
            }
            print("[ORACLE] mode flags: " + " ".join(
                f"{k}={'on' if v else 'off'}" for k, v in _mode_flags.items())
                + f" ORACLE_MODE={self.oracle_mode}")
        except Exception:
            pass

    def load_trading_history(self):
        """Load historical trades for learning"""
        self.history_file = 'trading_history.json'
        if os.path.exists(self.history_file):
            with open(self.history_file, 'r') as f:
                self.trading_history = json.load(f)
        else:
            self.trading_history = {
                'trades': [],
                'performance_metrics': {},
                'learned_patterns': {}
            }

    def save_trading_history(self):
        """Save trading history for future learning.

        Atomic + lock-serialized via json_store. self.trading_history is the
        authoritative in-memory copy, so the on-disk state is replaced wholesale
        (dict-shaped store) -- but the write itself is now crash-safe and won't
        interleave with another writer.
        """
        json_store.replace_items(self.history_file,
                                 lambda _cur: self.trading_history)

    def load_ml_model(self):
        """Load or initialize ML model for trade optimization"""
        self.model_file = 'trade_optimizer.pkl'
        if os.path.exists(self.model_file):
            with open(self.model_file, 'rb') as f:
                self.ml_model = pickle.load(f)
        else:
            # Initialize simple scoring model
            self.ml_model = {
                'weights': {
                    'delta': 0.30,
                    'gamma': 0.10,
                    'theta': 0.15,
                    'vega': 0.10,
                    'iv': 0.15,
                    'moneyness': 0.20
                },
                'success_patterns': [],
                'failure_patterns': []
            }

    def save_ml_model(self):
        """Save ML model after updates"""
        with open(self.model_file, 'wb') as f:
            pickle.dump(self.ml_model, f)

    def get_account(self):
        """Get account information"""
        response = requests.get(f"{self.base_url}/v2/account", headers=self.headers)
        return response.json() if response.status_code == 200 else None

    def get_positions(self):
        """Get current positions.

        Best-effort: returns [] on any non-200. Used by display / iteration
        callers that tolerate a stale/empty read. Safety-critical count paths
        (risk check, portfolio-greek gate) MUST use ``_get_positions_checked``
        instead, so a transient API error is never read as an empty book.
        """
        response = requests.get(f"{self.base_url}/v2/positions", headers=self.headers)
        return response.json() if response.status_code == 200 else []

    def _get_positions_checked(self, retries: int = 2):
        """Fetch open positions, distinguishing a REAL empty book from an API
        error.

        Returns the parsed list on HTTP 200 (which may legitimately be []).
        RAISES RuntimeError after exhausting retries on any non-200 status or
        transport error. Safety-critical callers rely on this: a rate-limit
        (HTTP 429) during a scan burst must never be silently read as "zero
        open positions", which would wave a trade straight through the
        max-concurrent / per-underlying / portfolio-greek caps.
        """
        import time
        last = None
        for attempt in range(int(retries) + 1):
            try:
                resp = requests.get(f"{self.base_url}/v2/positions",
                                    headers=self.headers, timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    return data if isinstance(data, list) else []
                last = f"HTTP {resp.status_code}"
            except Exception as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < int(retries):
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(
            f"positions fetch failed after {int(retries) + 1} tries: {last}")

    def get_orders(self):
        """Get current orders"""
        response = requests.get(f"{self.base_url}/v2/orders", headers=self.headers)
        return response.json() if response.status_code == 200 else []

    def _humanize_risk_breaches(self, risk_verdict: Dict) -> str:
        """Map raw risk-engine breach codes to a human-readable explanation."""
        try:
            max_conc = self.risk_engine.limits.max_concurrent
        except Exception:
            max_conc = "?"
        labels = {
            "max_concurrent": (f"the maximum number of concurrent open positions "
                               f"is already reached (limit {max_conc})"),
            "over_budget": "the trade cost exceeds the per-trade budget",
            "daily_loss_limit": "today's realized loss limit has been hit",
            "kill_switch": "the daily loss kill-switch is tripped",
            "pdt_block": "pattern-day-trader headroom is exhausted",
            "pdt_unknown": "pattern-day-trader headroom could not be verified",
            "nonpositive_cost": "the computed trade cost was not positive",
            "risk_engine_unavailable": "the risk engine is unavailable",
            "exception": "the risk engine hit an unexpected error",
        }
        breaches = risk_verdict.get("breaches") or []
        parts = [labels.get(b, b) for b in breaches]
        return "; ".join(parts) if parts else (risk_verdict.get("reason") or "blocked")

    @staticmethod
    def _occ_underlying(symbol: str) -> str:
        """Extract the underlying root from an OCC option symbol.

        OCC format is ROOT + YYMMDD + C/P + 8-digit strike, i.e. the trailing 15
        characters encode date+type+strike. Returns the uppercased root, or the
        uppercased symbol unchanged if it doesn't look like an OCC option.
        """
        s = (symbol or "").upper()
        if len(s) > 15 and s[-15:-8] and s[-9] in ("C", "P") and s[-8:].isdigit():
            return s[:-15]
        return s

    @staticmethod
    def _build_adopted_row(pos: Dict, levels: Optional[Dict] = None) -> Optional[Dict]:
        """Build an active_trades row for an untracked live broker position.

        Pure / no network. Used by reconcile_open_trades to ADOPT an OCC-option
        position that exists at the broker but was never persisted to tracking
        (the lost-update race). Returns None for non-OCC symbols (e.g. equities)
        or a missing/invalid entry price / quantity. `levels` is the result of
        calculate_dynamic_levels(underlying); when None or incomplete it falls
        back to the same static defaults monitor_positions uses (0.10 / 0.20 /
        0.05). entry_time is FRESH (now) so the carryover flush treats the
        adopted trade as belonging to the current session and manages it normally
        rather than force-closing it on sight.
        """
        sym = (pos.get('symbol') or '').upper()
        underlying = SmartOptionsTrader._occ_underlying(sym)
        if not sym or underlying == sym:
            return None  # not a parseable OCC option (equity / unknown)
        try:
            entry_price = float(pos.get('avg_entry_price') or 0)
            quantity = int(float(pos.get('qty') or 0))
        except (TypeError, ValueError):
            return None
        if entry_price <= 0 or quantity == 0:
            return None

        levels = levels or {}
        sl = levels.get('stop_loss_percent', 0.10)
        tp = levels.get('take_profit_percent', 0.20)
        td = levels.get('trailing_stop_distance', 0.05)
        return {
            'order_id': None,
            'symbol': sym,
            'underlying_symbol': underlying,
            'entry_price': entry_price,
            'entry_bid': None,
            'entry_ask': None,
            'quantity': quantity,
            'dynamic_stop_loss_percent': sl,
            'dynamic_take_profit_percent': tp,
            'trailing_stop_distance': td,
            'stop_loss_trigger': entry_price * (1 - sl),
            'take_profit_trigger': entry_price * (1 + tp),
            'partial_close_done': False,
            'trailing_stop_active': False,
            'highest_price': entry_price,
            'entry_time': datetime.now().isoformat(),
            'market_conditions': {
                'volatility': levels.get('volatility', 0.0),
                'momentum': levels.get('momentum', 0.0),
                'market_regime': levels.get('market_regime', 'ranging'),
            },
            'source': SCHEDULER_SOURCE,
            'adopted': True,
        }

    @staticmethod
    def _occ_parse(symbol: str):
        """Parse an OCC option symbol -> (underlying, 'call'/'put', strike).

        Returns (underlying, None, None) when the symbol isn't a parseable OCC
        option. Pure; no network. Strike is the 8-digit field / 1000.
        """
        s = (symbol or "").upper()
        if len(s) > 15 and s[-15:-8] and s[-9] in ("C", "P") and s[-8:].isdigit():
            underlying = s[:-15]
            opt_type = "call" if s[-9] == "C" else "put"
            try:
                strike = int(s[-8:]) / 1000.0
            except ValueError:
                strike = None
            return underlying, opt_type, strike
        return s, None, None

    def _fallback_greeks(self, opt_type, strike, underlying_price):
        """Heuristic per-contract greeks when a real snapshot is unavailable.

        Mirrors the delta heuristic and static vega/theta fallbacks used by
        select_best_option so the portfolio aggregate degrades gracefully
        (Phase 4 requirement 3). Returns magnitudes; sign handling lives in
        portfolio_risk. Never raises.
        """
        delta = 0.5
        try:
            if strike and underlying_price:
                if opt_type == "call":
                    delta = min(0.95, max(0.05,
                        (underlying_price - strike) / underlying_price * 0.7 + 0.5))
                else:
                    delta = abs(min(-0.05, max(-0.95,
                        (strike - underlying_price) / underlying_price * 0.7 - 0.5)))
        except Exception:
            delta = 0.5
        return {"delta": abs(delta), "vega": 0.10, "theta": 0.05}

    def _position_greeks(self, positions):
        """Build portfolio_risk-shaped position dicts from live Alpaca positions.

        For each option position: parse the OCC symbol for underlying/type/strike,
        read |qty|, and attach per-contract greeks — REAL snapshot greeks when
        available (delta/vega/theta), otherwise heuristic fallbacks. Fail-open:
        any per-position error is skipped rather than aborting the whole gate.
        Returns a list of {underlying, direction, qty, delta, vega, theta}.
        """
        out = []
        for p in positions or []:
            try:
                sym = p.get("symbol", "")
                underlying, opt_type, strike = self._occ_parse(sym)
                if opt_type is None:
                    continue  # not an option position
                try:
                    qty = abs(int(float(p.get("qty", 0) or 0)))
                except (TypeError, ValueError):
                    qty = 0
                if qty <= 0:
                    continue

                greeks = {}
                if not p.get("mock", False):
                    try:
                        greeks = self.get_option_snapshot(sym) or {}
                    except Exception:
                        greeks = {}

                have = (isinstance(greeks.get("delta"), (int, float)) and
                        isinstance(greeks.get("vega"), (int, float)) and
                        isinstance(greeks.get("theta"), (int, float)))
                if have:
                    g = {"delta": greeks["delta"], "vega": greeks["vega"],
                         "theta": greeks["theta"]}
                else:
                    price = None
                    try:
                        price = self.get_current_price(underlying)
                    except Exception:
                        price = None
                    g = self._fallback_greeks(opt_type, strike, price)

                out.append({
                    "underlying": underlying,
                    "direction": opt_type,
                    "qty": qty,
                    "delta": g["delta"],
                    "vega": g["vega"],
                    "theta": g["theta"],
                })
            except Exception:
                continue
        return out

    def _portfolio_greek_check(self, option, order_quantity):
        """Phase 4 aggregate-exposure gate (opt-in via USE_PORTFOLIO_GREEK_LIMITS).

        Projects this candidate onto the current book and tests the portfolio
        delta/vega/theta and same-direction/per-underlying caps. Returns a
        portfolio_risk verdict dict ({allowed, reason, breaches, current_*,
        projected_*}). Logs the requested current/projected greeks plus the
        decision.

        Fail policy: a real cap *breach* always blocks (allowed=False). What a
        computation error (missing greeks, snapshot/network hiccup) does is
        controlled by PORTFOLIO_GREEK_STRICT:
          * OFF (default): FAIL OPEN — log loudly and allow, treating greeks as
            advisory/fallback data; the fail-closed risk engine that runs
            immediately after remains the authoritative capital-protection block.
          * ON: FAIL CLOSED — block the entry, because a safety gate that cannot
            evaluate the book provides no protection (this is the mode that would
            have stopped the same-direction pile-ups seen in the blow-up review).
        A no-op (allowed=True) is returned when the gate is disabled.
        """
        if not getattr(self, "use_portfolio_greek_limits", False) or not self.portfolio_limits:
            return {"allowed": True, "reason": "disabled", "breaches": []}
        try:
            from portfolio_risk import check_portfolio_limits, summarize_for_log
            # Strict fetch: a transient API error RAISES here, routing to this
            # gate's except handler (which fails closed when
            # PORTFOLIO_GREEK_STRICT is on) rather than silently checking an
            # empty book.
            positions = self._get_positions_checked()
            current = self._position_greeks(positions if isinstance(positions, list) else [])
            new_trade = {
                "underlying": self._occ_underlying(option.get("symbol", ""))
                              or (self.ticker or "").upper(),
                "direction": option.get("type", "call"),
                "qty": int(order_quantity or 1),
                "delta": option.get("delta", 0.0),
                "vega": option.get("vega", 0.0),
                "theta": option.get("theta", 0.0),
            }
            verdict = check_portfolio_limits(current, new_trade, self.portfolio_limits)
            print(f"[PORTFOLIO] {summarize_for_log(verdict)}")
            print(f"[PORTFOLIO] same_direction={verdict['same_direction']}->"
                  f"{verdict['projected_same_direction']} "
                  f"per_underlying={verdict['per_underlying']}->"
                  f"{verdict['projected_per_underlying']}")
            if verdict["allowed"]:
                print("[PORTFOLIO] decision: OK")
            else:
                print(f"[PORTFOLIO] decision: BLOCKED reason={verdict['reason']}")
            return verdict
        except Exception as e:
            if getattr(self, "portfolio_greek_strict", False):
                # Strict mode: a gate that cannot evaluate the book must not wave
                # the trade through. Block; the caller treats allowed=False as a
                # veto and the fail-closed risk engine never even runs.
                print(f"[PORTFOLIO] check error, FAILING CLOSED (strict): {e}")
                return {"allowed": False,
                        "reason": f"greek_check_error:{type(e).__name__}",
                        "breaches": ["greek_computation_error"]}
            # Legacy default: fail open, but say so loudly (the fail-closed risk
            # engine still runs immediately after this gate).
            print(f"[PORTFOLIO] check error, FAILING OPEN (set "
                  f"PORTFOLIO_GREEK_STRICT=true to block instead): {e}")
            return {"allowed": True, "reason": f"error:{type(e).__name__}", "breaches": []}

    def _risk_check(self, trade_cost, qty: int = 1, may_day_trade: bool = True):
        """Run the fail-closed risk engine before an order is placed.

        Gathers live inputs:
          * open_positions     = len(get_positions())
          * realized_pnl_today = account equity - last_equity (today's P/L)
          * pdt_remaining      = PDTTracker day-trade headroom
        Fail-closed: if the engine is missing or any required input can't be
        fetched, the trade is BLOCKED (RiskEngine.check already returns
        allowed=False on a None input). Entries are treated as potential day
        trades (may_day_trade=True) so PDT headroom is enforced conservatively.
        Returns the engine verdict dict {allowed, reason, breaches}.
        """
        if self.risk_engine is None:
            return {"allowed": False, "reason": "risk_engine_unavailable",
                    "breaches": ["risk_engine_unavailable"]}
        try:
            # Strict fetch: a transient API error RAISES here and is caught by
            # the fail-closed handler below (open_positions can never be a
            # falsely-zero count that bypasses the max-concurrent cap).
            positions = self._get_positions_checked()
            open_positions = len(positions) if isinstance(positions, list) else None

            # Per-underlying concentration cap input (opt-in via
            # MAX_POSITIONS_PER_UNDERLYING). Count open option positions whose
            # OCC symbol resolves to the current underlying. Fail-open: if this
            # can't be computed, pass None so the cap is simply skipped.
            positions_for_underlying = None
            try:
                if isinstance(positions, list) and self.ticker:
                    positions_for_underlying = sum(
                        1 for p in positions
                        if self._occ_underlying(p.get('symbol', '')) == self.ticker.upper()
                    )
            except Exception:
                positions_for_underlying = None

            # Today's P/L for the kill-switch / daily-loss gate.
            #  * Default (USE_REALIZED_PNL_KILLSWITCH off): legacy behavior =
            #    account equity - last_equity. This includes the *unrealized*
            #    mark of every open option, so a transient intraday drawdown on
            #    open contracts can trip the switch.
            #  * Phase 4 fix (flag on): use *realized* dollar P/L for today only
            #    (RealizedPnLTracker, resets daily). Unrealized option marks no
            #    longer trip the switch; closed-trade losses still do.
            realized_pnl_today = None
            if getattr(self, 'use_realized_pnl_killswitch', False):
                try:
                    from realized_pnl_tracker import RealizedPnLTracker
                    realized_pnl_today = RealizedPnLTracker().get_today_realized()
                except Exception:
                    realized_pnl_today = None
            else:
                acct = self.get_account() or {}
                equity = acct.get('equity')
                last_equity = acct.get('last_equity')
                if equity is not None and last_equity is not None:
                    realized_pnl_today = float(equity) - float(last_equity)

            pdt_remaining = None
            try:
                from pdt_tracker import PDTTracker
                pdt_remaining = PDTTracker().get_remaining_day_trades()
            except Exception:
                pdt_remaining = None

            return self.risk_engine.check(
                trade_cost=trade_cost,
                realized_pnl_today=realized_pnl_today,
                open_positions=open_positions,
                pdt_remaining=pdt_remaining,
                may_day_trade=may_day_trade,
                positions_for_underlying=positions_for_underlying,
            )
        except Exception as e:
            return {"allowed": False,
                    "reason": f"risk_input_error:{type(e).__name__}",
                    "breaches": ["risk_input_error"]}

    def _record_blocked_decision(self, option, underlying_symbol, dynamic_levels,
                                 quote, qty, risk_verdict):
        """Record a risk-blocked entry as a SKIP decision (verdict in risk_json).

        Observational only; never raises into the trading path. Shadow recorder
        (episodes.db) and research ledger (research_ledger.db) are independent
        sinks sharing the same decision_id when both are active. This ensures
        blocked trades are not silently dropped from the episode record.
        """
        did = None
        if getattr(self, 'shadow_recorder', None):
            try:
                analysis_ctx = {
                    'direction': (option.get('type') or 'call').upper(),
                    'momentum': dynamic_levels.get('momentum', 0),
                    'confidence': option.get('score', 0),
                    'should_trade': False,
                }
                did = self.shadow_recorder.on_decision(
                    symbol=option['symbol'],
                    underlying=underlying_symbol,
                    analysis=analysis_ctx,
                    quote=quote,
                    entry_premium=(quote or {}).get('ask'),
                    qty=qty,
                    mode='live-paper-blocked',
                    as_of=datetime.now().isoformat(),
                    day_of_week=datetime.now().weekday(),
                    risk=risk_verdict,
                )
                print("[RISK] Blocked decision recorded to episodes.db")
            except Exception as e:
                print(f"[RISK] block-record failed: {e}")

        # Research ledger (flag-gated, fail-open): immutable snapshot of the
        # rejected candidate with a machine reason code. Reuses the episode
        # decision_id when the shadow recorder produced one.
        if getattr(self, 'research_capture', None):
            try:
                _reason = (risk_verdict or {}).get('reason') or 'risk_blocked'
                self.research_capture.on_candidate(
                    decision_id=did, accepted=False,
                    reject_code=f"risk_blocked:{_reason}",
                    symbol=option.get('symbol'), underlying=underlying_symbol,
                    quote=quote,
                    direction=(option.get('type') or 'call').upper(),
                    score=option.get('score'),
                    signals={'momentum': dynamic_levels.get('momentum', 0)},
                    sizing={'qty': qty}, risk=risk_verdict,
                    dynamic_levels=dynamic_levels)
            except Exception:
                pass

    # ----------------------------------------------------------------------- #
    # Operational safety: duplicate guard / stale quote / fill readback /
    # restart reconciliation. All additive; the trading path calls these.
    # ----------------------------------------------------------------------- #
    @staticmethod
    def _parse_alpaca_ts(ts_str):
        """Parse an Alpaca RFC3339 timestamp to an aware UTC datetime.

        Handles a trailing 'Z' and nanosecond precision (truncated to micros).
        Returns None if it cannot be parsed.
        """
        if not ts_str:
            return None
        try:
            from datetime import timezone
            s = str(ts_str).strip()
            if s.endswith('Z'):
                s = s[:-1] + '+00:00'
            if '.' in s:
                head, frac = s.split('.', 1)
                tz = ''
                for sign in ('+', '-'):
                    idx = frac.find(sign)
                    if idx != -1:
                        tz, frac = frac[idx:], frac[:idx]
                        break
                s = f"{head}.{frac[:6]}{tz}"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            return None

    def _quote_is_fresh(self, quote):
        """True if the quote timestamp is within quote_max_age_sec of now.

        Fail-closed: a missing/unparseable timestamp is treated as STALE so a
        trade is never placed on an unverifiable quote.
        """
        from datetime import timezone
        ts = self._parse_alpaca_ts((quote or {}).get('ts'))
        if ts is None:
            return False
        age = (datetime.now(timezone.utc) - ts).total_seconds()
        return abs(age) <= self.quote_max_age_sec

    def _has_open_or_pending(self, option_symbol):
        """Duplicate-order guard.

        True if there is already a live position, a pending/open order, or a
        tracked active trade for this exact option symbol. Fail-closed on the
        broker checks: if positions or orders cannot be fetched, return True
        (treat as duplicate) so an unguarded re-entry can never slip through.
        A corrupt local tracker is ignored (broker state is authoritative).
        """
        try:
            positions = self.get_positions()
            if not isinstance(positions, list):
                return True
            for p in positions:
                if p.get('symbol') == option_symbol and float(p.get('qty', 0) or 0) != 0:
                    return True
        except Exception:
            return True

        try:
            open_states = {'new', 'accepted', 'pending_new', 'partially_filled',
                           'accepted_for_bidding', 'held', 'pending_replace'}
            for o in (self.get_orders() or []):
                if o.get('symbol') == option_symbol and o.get('status') in open_states:
                    return True
        except Exception:
            return True

        try:
            if os.path.exists('active_trades.json'):
                with open('active_trades.json', 'r') as f:
                    for t in json.load(f):
                        if t.get('symbol') == option_symbol:
                            return True
        except Exception:
            pass

        return False

    def _await_fill(self, order_id, *, on_update=None):
        """Poll an order until it reaches a terminal state or the wait expires.

        Returns the latest order dict (or None). Lets the caller read the REAL
        filled_avg_price / filled_qty instead of assuming the quote ask, and
        detect rejected / canceled / partial fills.
        """
        import time
        terminal = {'filled', 'canceled', 'rejected', 'expired', 'done_for_day'}
        latest = None
        deadline = time.time() + self.fill_wait_sec
        while True:
            try:
                resp = requests.get(f"{self.base_url}/v2/orders/{order_id}",
                                    headers=self.headers)
                if resp.status_code == 200:
                    latest = resp.json()
                    if on_update and latest.get('status') == 'partially_filled':
                        on_update(latest)
                    if latest.get('status') in terminal:
                        return latest
            except Exception:
                pass
            if time.time() >= deadline:
                return latest
            time.sleep(self.fill_poll_sec)

    def reconcile_open_trades(self):
        """Re-sync tracked active trades against live Alpaca positions on startup.

        * Tracked trade with NO live position -> it closed while the bot was
          down: record the outcome (net via the close path) and drop it.
        * Live position with NO tracked trade -> surfaced as untracked (external
          / manual entry); left in place, only logged.
        Rewrites active_trades.json with the still-open tracked trades. Skips
        safely (no destructive change) if positions cannot be fetched.
        """
        active_file = 'active_trades.json'
        if not os.path.exists(active_file):
            return

        try:
            positions = self.get_positions()
        except Exception as e:
            print(f"[RECONCILE] Could not fetch positions (skipping): {e}")
            return
        if not isinstance(positions, list):
            print("[RECONCILE] Positions unavailable (skipping).")
            return

        pos_by_symbol = {p.get('symbol'): p for p in positions}

        # Hold the lock across the whole read-modify-write so a concurrent order
        # append can't be lost between our read and write.
        with json_store.locked(active_file):
            active_trades = json_store.read_json(active_file, [])
            if not isinstance(active_trades, list):
                active_trades = []

            still_open = []
            closed = 0
            for trade in active_trades:
                sym = trade.get('symbol')
                if sym in pos_by_symbol:
                    still_open.append(trade)
                    continue
                closed_pnl = 0
                try:
                    last = self.get_option_price(sym)
                    entry_price = trade.get('entry_price')
                    if last and entry_price:
                        exit_px = last.get('mid') or last.get('ask') or last.get('bid') or 0
                        if exit_px and entry_price:
                            closed_pnl = ((exit_px - entry_price) / entry_price) * 100
                except Exception:
                    closed_pnl = 0
                print(f"[RECONCILE] {sym} no longer held; recording close "
                      f"(~{closed_pnl:+.1f}%).")
                try:
                    self.record_trade_outcome(trade, 'reconciled_closed', closed_pnl)
                except Exception as e:
                    print(f"[RECONCILE] record_trade_outcome failed for {sym}: {e}")
                closed += 1

            # AUTO-ADOPT: a live broker position with no tracked trade is one the
            # order path placed but the lost-update race dropped from tracking.
            # Adopt OCC-option positions so the normal monitor/stop/TP/EOD path
            # manages them; skip equities and bad rows. Recorded with a fresh
            # entry_time and source=scheduler so they behave like a same-session
            # trade. This recovers the current orphans and is a permanent net.
            tracked = {t.get('symbol') for t in active_trades}
            adopted = 0
            for sym, p in pos_by_symbol.items():
                if sym in tracked:
                    continue
                try:
                    levels = self.calculate_dynamic_levels(self._occ_underlying(sym))
                except Exception:
                    levels = None
                row = self._build_adopted_row(p, levels)
                if row is None:
                    print(f"[RECONCILE] Untracked live position: {sym} "
                          f"(qty {p.get('qty')}). Not adopted (non-option/invalid).")
                    continue
                still_open.append(row)
                adopted += 1
                print(f"[RECONCILE] Adopted {sym} qty={row['quantity']} "
                      f"@ {row['entry_price']:.2f} "
                      f"(SL {row['dynamic_stop_loss_percent']:.0%}/"
                      f"TP {row['dynamic_take_profit_percent']:.0%}).")

            if not json_store.atomic_write_json(active_file, still_open):
                print(f"[RECONCILE] Could not write {active_file}")

        print(f"[RECONCILE] {len(still_open)} open / {closed} closed-out / "
              f"{adopted} adopted.")

    def get_market_status(self):
        """Check if market is open"""
        response = requests.get(f"{self.base_url}/v2/clock", headers=self.headers)
        if response.status_code == 200:
            return response.json()
        else:
            return {'is_open': False}

    def get_current_price(self, ticker=None):
        """Get current stock price using last trade price"""
        symbol = ticker or self.ticker
        if not symbol:
            return None

        # Use last trade price for most accurate current price
        response = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/trades/latest",
            headers=self.headers,
            params={'feed': 'iex'}  # Use IEX data for free tier
        )
        if response.status_code == 200:
            data = response.json()
            return float(data['trade']['p'])  # 'p' = price
        return None

    def get_price_history(self, ticker: str = None, days: int = 10) -> List[float]:
        """Get historical prices for volatility calculation"""
        symbol = ticker or self.ticker
        if not symbol:
            return []

        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)

        response = requests.get(
            f"{self.data_url}/v2/stocks/{symbol}/bars",
            headers=self.headers,
            params={
                'timeframe': '1Day',
                'start': start_time.strftime('%Y-%m-%d'),
                'end': end_time.strftime('%Y-%m-%d'),
                'limit': days + 5,
                'feed': 'iex'  # Use IEX data for free tier
            }
        )

        if response.status_code == 200:
            data = response.json()
            bars = data.get('bars', [])
            # IEX returns bars as a list, not nested by symbol
            return [float(bar['c']) for bar in bars]
        return []

    def get_daily_bars(self, ticker: str = None, days: int = 40) -> Dict:
        """Daily closes AND volumes (same endpoint as get_price_history).

        Returns {'closes': [...], 'volumes': [...]}; empty lists on failure.
        Used by the shadow strategy layer (volume confirmation).
        """
        symbol = ticker or self.ticker
        if not symbol:
            return {'closes': [], 'volumes': []}

        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        try:
            response = requests.get(
                f"{self.data_url}/v2/stocks/{symbol}/bars",
                headers=self.headers,
                params={
                    'timeframe': '1Day',
                    'start': start_time.strftime('%Y-%m-%d'),
                    'end': end_time.strftime('%Y-%m-%d'),
                    'limit': days + 5,
                    'feed': 'iex'
                }
            )
            if response.status_code == 200:
                bars = response.json().get('bars', []) or []
                return {
                    'closes': [float(bar['c']) for bar in bars],
                    'volumes': [float(bar.get('v') or 0) for bar in bars],
                }
        except Exception:
            pass
        return {'closes': [], 'volumes': []}

    def calculate_volatility(self, ticker: str = None) -> float:
        """Calculate historical volatility"""
        # ~30 calendar days (~20 trading bars / ~19 returns) for a stable
        # annualized vol estimate. The default 10-day window only gave ~6
        # returns, which is far too noisy.
        prices = self.get_price_history(ticker, days=30)
        if len(prices) < 2:
            return 0.20  # Default 20% volatility

        # Calculate daily returns
        returns = []
        for i in range(1, len(prices)):
            daily_return = (prices[i] - prices[i-1]) / prices[i-1]
            returns.append(daily_return)

        if not returns:
            return 0.20

        # Calculate standard deviation of returns (volatility)
        mean_return = sum(returns) / len(returns)
        variance = sum([(r - mean_return) ** 2 for r in returns]) / len(returns)
        volatility = math.sqrt(variance) * math.sqrt(252)  # Annualized volatility

        return min(max(volatility, 0.10), 0.80)  # Cap between 10% and 80%

    def calculate_momentum(self, ticker: str = None) -> float:
        """Calculate momentum indicator"""
        # ~15 calendar days (~10 trading bars) guarantees the 3- and 5-bar
        # momentum/smoothing windows always have data. A 5-day window could
        # drop to ~3 bars after a weekend, making momentum unreliable.
        prices = self.get_price_history(ticker, days=15)
        if len(prices) < 3:
            return 0

        # Calculate momentum as recent price change
        recent_momentum = (prices[-1] - prices[-3]) / prices[-3] if len(prices) >= 3 else 0

        # Smooth momentum with moving average
        if len(prices) >= 5:
            recent_avg = sum(prices[-3:]) / 3
            older_avg = sum(prices[-5:-2]) / 3
            trend_momentum = (recent_avg - older_avg) / older_avg
            momentum = (recent_momentum + trend_momentum) / 2
        else:
            momentum = recent_momentum

        return momentum

    def get_market_regime(self, ticker: str = None) -> str:
        """Determine market regime (trending, ranging, volatile)"""
        volatility = self.calculate_volatility(ticker)
        momentum = abs(self.calculate_momentum(ticker))

        if volatility > 0.30:
            return "volatile"
        elif momentum > 0.05:
            return "trending"
        else:
            return "ranging"

    @staticmethod
    def _load_pop_calibration(path: str, min_bucket_trades: int = 20,
                              fallback_offset_pp: float = 28.0):
        """Build a PoP calibration curve for the profitability gate.

        Prefers a measured floor-bucket curve (raw-PoP 0.1 bucket -> mean
        corrected_pop) read from the PoP-recal shadow ledger, keeping only
        buckets with at least ``min_bucket_trades`` samples. Falls back to a flat
        ``{"offset_pp": fallback_offset_pp}`` when the ledger is missing, empty,
        or unparseable. Never raises -> the gate degrades to a safe offset or
        (if that too is invalid) legacy behavior.
        """
        try:
            import json as _json
            import os as _os
            from collections import defaultdict as _dd
            buckets = _dd(list)
            if path and _os.path.exists(path):
                with open(path) as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = _json.loads(line)
                        except Exception:
                            continue
                        raw = rec.get('raw_pop')
                        corr = rec.get('corrected_pop')
                        if raw is None or corr is None:
                            continue
                        b = int(float(raw) * 10) / 10.0
                        buckets[f"{b:.1f}"].append(float(corr))
            curve = {k: sum(v) / len(v)
                     for k, v in buckets.items()
                     if len(v) >= max(1, int(min_bucket_trades))}
            if curve:
                return curve
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[POP RECAL] curve load failed ({exc}); using flat offset")
        try:
            off = float(fallback_offset_pp)
            if off > 0:
                return {"offset_pp": off}
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def _load_session_bias(path: str, leverage: float = 20.0,
                           min_abs_t: float = 2.0):
        """Build the session_bias gate rule from a measured eval artifact.

        Reads ``session_signal_eval_live.json`` (session_signal_eval.py
        output) and extracts, per side, the net rest-of-session underlying
        drift mean (in bp) and its t-stat (mean / se_mean). Returns the rule
        dict consumed by profitability_validator.DEFAULT_RULES['session_bias']
        or None on any problem (fail-open -> legacy gate behavior).
        """
        try:
            import json as _json
            with open(path, encoding='utf-8') as fh:
                ev = _json.load(fh)
            by_dir = ev.get('by_direction') or {}
            rule = {'leverage': float(leverage), 'min_abs_t': float(min_abs_t)}
            for side, key in (('call', 'long (CALL)'), ('put', 'short (PUT)')):
                s = (by_dir.get(key) or {}).get('intraday_net') or {}
                n, mean, se = s.get('n'), s.get('mean'), s.get('se_mean')
                if not n or mean is None or not se:
                    return None
                rule[f'{side}_bp'] = float(mean) * 1e4
                rule[f'{side}_t'] = float(mean) / float(se)
            return rule
        except Exception as exc:
            print(f"[SESSION BIAS] load failed ({exc}); gate unchanged")
            return None

    def calculate_dynamic_levels(self, ticker: str = None, current_price: float = None) -> Dict:
        """Calculate dynamic stop loss and take profit levels"""
        volatility = self.calculate_volatility(ticker)
        momentum = self.calculate_momentum(ticker)
        market_regime = self.get_market_regime(ticker)

        # Base adjustments
        vol_multiplier = 1 + (volatility - 0.20) * 2  # Adjust based on volatility
        momentum_multiplier = 1 + abs(momentum) * 5  # Adjust based on momentum

        # Regime-based adjustments
        regime_adjustments = {
            "volatile": {"stop_multiplier": 1.5, "profit_multiplier": 1.8},
            "trending": {"stop_multiplier": 0.8, "profit_multiplier": 1.5},
            "ranging": {"stop_multiplier": 1.2, "profit_multiplier": 1.0}
        }

        regime_adj = regime_adjustments.get(market_regime, {"stop_multiplier": 1.0, "profit_multiplier": 1.0})

        # Calculate dynamic stop loss
        dynamic_stop_loss = self.base_stop_loss * vol_multiplier * regime_adj["stop_multiplier"]
        dynamic_stop_loss = min(max(dynamic_stop_loss, self.base_stop_loss), self.max_stop_loss)

        # Calculate dynamic take profit
        dynamic_take_profit = self.base_take_profit * momentum_multiplier * regime_adj["profit_multiplier"]
        dynamic_take_profit = min(max(dynamic_take_profit, self.base_take_profit), self.max_take_profit)

        # Trailing stop adjustments
        if momentum > 0.03:  # Strong upward momentum
            trailing_distance = self.trailing_stop_distance * 0.7  # Tighter trailing
        elif momentum < -0.03:  # Strong downward momentum
            trailing_distance = self.trailing_stop_distance * 1.5  # Looser trailing
        else:
            trailing_distance = self.trailing_stop_distance

        return {
            "stop_loss_percent": dynamic_stop_loss,
            "take_profit_percent": dynamic_take_profit,
            "trailing_stop_distance": trailing_distance,
            "volatility": volatility,
            "momentum": momentum,
            "market_regime": market_regime,
            "vol_multiplier": vol_multiplier,
            "momentum_multiplier": momentum_multiplier
        }

    def get_option_price(self, symbol):
        """Get current option price using latest quotes endpoint"""
        try:
            response = requests.get(
                f"{self.data_url}/v1beta1/options/quotes/latest",
                headers=self.headers,
                params={'symbols': symbol, 'feed': 'indicative'}
            )

            if response.status_code == 200:
                data = response.json()
                # Response format: {"quotes": {"SYMBOL": {...}}}
                if 'quotes' in data and symbol in data['quotes']:
                    quote = data['quotes'][symbol]
                    bid = float(quote.get('bp', 0))
                    ask = float(quote.get('ap', 0))

                    if bid > 0 or ask > 0:
                        return {
                            'bid': bid,
                            'ask': ask,
                            'mid': (bid + ask) / 2 if (bid > 0 and ask > 0) else (ask if ask > 0 else bid),
                            'ts': quote.get('t'),
                            'bid_size': quote.get('bs'), 'ask_size': quote.get('as'),
                        }

            print(f"[OPTION PRICE] No quote data for {symbol}, status: {response.status_code}")
            return None
        except Exception as e:
            print(f"[OPTION PRICE ERROR] {symbol}: {e}")
            return None

    def get_option_snapshot(self, symbol):
        """Fetch real Greeks + implied volatility for one contract (fail-open).

        Hits Alpaca's options snapshots endpoint and returns a dict containing
        only the fields actually present, among {delta, gamma, theta, vega, iv}.
        Returns {} when the snapshot, greeks, or IV are unavailable (e.g. on the
        indicative feed, for some 0DTE contracts, or on any error) so callers can
        fall back to heuristic values. Never raises.
        """
        try:
            response = requests.get(
                f"{self.data_url}/v1beta1/options/snapshots",
                headers=self.headers,
                params={'symbols': symbol, 'feed': 'indicative'},
            )
            if response.status_code != 200:
                return {}
            data = response.json() or {}
            snap = (data.get('snapshots') or {}).get(symbol) or {}
            return self._parse_snapshot_greeks(snap)
        except Exception as e:
            print(f"[GREEKS ERROR] {symbol}: {e}")
            return {}

    def get_option_prices(self, symbols):
        """Batched latest-quote fetch: {symbol: {bid,ask,mid,ts}}.

        Same data as get_option_price but one HTTP request per chunk of
        symbols instead of one per symbol. Pricing every strike one-by-one
        made a 50+ symbol scan take 15-20 min and triggered HTTP 429 storms;
        the quotes endpoint accepts comma-separated `symbols`, so the whole
        option chain is fetched up front here. Fail-open: symbols without a
        usable quote (or on any error/non-200) are simply absent from the map;
        callers fall back to the existing "no quote -> skip" path. Never raises.
        """
        out: Dict = {}
        syms = [s for s in dict.fromkeys(symbols) if s]  # dedupe, keep order
        for i in range(0, len(syms), 100):
            chunk = syms[i:i + 100]
            try:
                response = requests.get(
                    f"{self.data_url}/v1beta1/options/quotes/latest",
                    headers=self.headers,
                    params={'symbols': ','.join(chunk), 'feed': 'indicative'},
                )
                if response.status_code != 200:
                    print(f"[OPTION PRICE] batch status {response.status_code} "
                          f"for {len(chunk)} symbol(s)")
                    continue
                quotes = (response.json() or {}).get('quotes') or {}
                for sym, quote in quotes.items():
                    bid = float(quote.get('bp', 0))
                    ask = float(quote.get('ap', 0))
                    if bid > 0 or ask > 0:
                        out[sym] = {
                            'bid': bid,
                            'ask': ask,
                            'mid': (bid + ask) / 2 if (bid > 0 and ask > 0) else (ask if ask > 0 else bid),
                            'ts': quote.get('t'),
                        }
            except Exception as e:
                print(f"[OPTION PRICE ERROR] batch: {e}")
        return out

    def get_option_snapshots(self, symbols):
        """Batched snapshot fetch: {symbol: {delta,gamma,theta,vega,iv}}.

        Greeks/IV for many contracts in one (chunked) request, mirroring
        get_option_snapshot. Only present numeric fields are returned per
        symbol; missing symbols are absent so callers keep their fallbacks.
        Fail-open; never raises.
        """
        out: Dict = {}
        syms = [s for s in dict.fromkeys(symbols) if s]
        for i in range(0, len(syms), 100):
            chunk = syms[i:i + 100]
            try:
                response = requests.get(
                    f"{self.data_url}/v1beta1/options/snapshots",
                    headers=self.headers,
                    params={'symbols': ','.join(chunk), 'feed': 'indicative'},
                )
                if response.status_code != 200:
                    continue
                snaps = (response.json() or {}).get('snapshots') or {}
                for sym, snap in snaps.items():
                    out[sym] = self._parse_snapshot_greeks(snap or {})
            except Exception as e:
                print(f"[GREEKS ERROR] batch: {e}")
        return out

    @staticmethod
    def _parse_snapshot_greeks(snapshot: Dict) -> Dict:
        """Pure parser: extract {delta,gamma,theta,vega,iv} from a snapshot dict.

        Alpaca's snapshot carries a `greeks` object (delta/gamma/theta/vega/rho)
        and a top-level `impliedVolatility`. Only numeric, present values are
        returned; missing/non-numeric fields are omitted so the caller keeps its
        fallback. No network, fully unit-testable.
        """
        out: Dict = {}
        if not isinstance(snapshot, dict):
            return out
        greeks = snapshot.get('greeks') or {}
        if isinstance(greeks, dict):
            for src, dst in (('delta', 'delta'), ('gamma', 'gamma'),
                             ('theta', 'theta'), ('vega', 'vega')):
                val = greeks.get(src)
                if isinstance(val, (int, float)):
                    out[dst] = float(val)
        iv = snapshot.get('impliedVolatility')
        if isinstance(iv, (int, float)):
            out['iv'] = float(iv)
        return out

    @staticmethod
    def _apply_real_greeks(option_data: Dict, snapshot_greeks: Dict) -> str:
        """Override fallback Greeks/IV in-place with real snapshot values.

        For each of delta/gamma/theta/vega/iv, uses the real value when present
        in `snapshot_greeks`, otherwise leaves the existing fallback untouched.
        Returns a human-readable log string tagging each field real/fallback.
        Pure (no network); the heart of the Phase 1 wiring and unit-tested.
        """
        fields = ('delta', 'gamma', 'theta', 'vega', 'iv')
        parts = []
        snapshot_greeks = snapshot_greeks or {}
        for f in fields:
            if f in snapshot_greeks and isinstance(snapshot_greeks[f], (int, float)):
                option_data[f] = float(snapshot_greeks[f])
                src = 'real'
            else:
                src = 'fallback'
            val = option_data.get(f)
            parts.append(f"{f}={val:.4f}({src})" if isinstance(val, (int, float))
                         else f"{f}=None({src})")
        return " ".join(parts)

    @staticmethod
    def _greeks_quality(snapshot_greeks: Optional[Dict]) -> Dict[str, str]:
        """Per-field source labels for the Greeks/IV carried on an option dict.

        'broker' when the field was actually overridden from a live snapshot
        (present and numeric, mirroring _apply_real_greeks), 'fallback' when
        the heuristic default is still in place. Callers must pass {} when the
        snapshot values were NOT applied (use_real_greeks off), so the labels
        always describe what is really in option_data, not what was available.
        Pure helper; unit-tested separately from the selection loop.
        """
        snapshot_greeks = snapshot_greeks or {}
        return {
            f: ('broker' if isinstance(snapshot_greeks.get(f), (int, float))
                else 'fallback')
            for f in ('delta', 'gamma', 'theta', 'vega', 'iv')
        }

    @staticmethod
    def _candidate_extra(option: Optional[Dict]) -> Optional[Dict]:
        """Evidence attachments for the research ledger's extra_json.

        Collects the per-field Greek quality labels and observed quote
        timestamp (stamped by select_best_option) and the skeptic's shadow
        review (stamped by the adversarial-thesis path) so later impact
        studies can join them to realized outcomes. Pure; returns None when
        nothing is attachable so legacy candidates keep an empty extra.
        """
        option = option or {}
        extra = {k: option.get(k)
                 for k in ('greeks_quality', 'quote_ts', 'thesis_review',
                           'scan_id', 'group_id', 'candidate_id',
                           'gross_expected_value', 'round_trip_costs',
                           'executable_ev')
                 if option.get(k) is not None}
        return extra or None

    def calculate_option_score(self, option: Dict) -> float:
        """Calculate option score using ML-enhanced model"""
        base_score = 0

        # Apply learned weights
        weights = self.ml_model['weights']

        # Delta score (prefer 0.5-0.7 for momentum)
        if 'delta' in option:
            delta_optimal = 0.6
            delta_score = (1 - abs(option['delta'] - delta_optimal)) * weights['delta']
            base_score += delta_score * 100

        # Gamma score (moderate gamma for flexibility)
        if 'gamma' in option:
            gamma_score = min(option['gamma'] * 10, 1) * weights['gamma']
            base_score += gamma_score * 100

        # Theta score (minimize time decay)
        if 'theta' in option:
            theta_penalty = abs(option['theta']) * weights['theta']
            base_score += (1 - min(theta_penalty, 1)) * 100

        # IV score (prefer reasonable IV)
        if 'iv' in option:
            iv_optimal = 0.25
            iv_score = (1 - abs(option['iv'] - iv_optimal)) * weights['iv']
            base_score += iv_score * 100

        # Moneyness score
        if 'moneyness' in option:
            moneyness_score = (1 - abs(option['moneyness'])) * weights['moneyness']
            base_score += moneyness_score * 100

        # Apply learned patterns boost/penalty
        pattern_adjustment = self.apply_learned_patterns(option)
        base_score *= (1 + pattern_adjustment)

        return min(max(base_score, 0), 100)

    def apply_learned_patterns(self, option: Dict) -> float:
        """Apply learned patterns from historical trades"""
        adjustment = 0

        # Check success patterns
        for pattern in self.ml_model.get('success_patterns', []):
            if self.matches_pattern(option, pattern):
                adjustment += 0.1

        # Check failure patterns
        for pattern in self.ml_model.get('failure_patterns', []):
            if self.matches_pattern(option, pattern):
                adjustment -= 0.15

        return adjustment

    def matches_pattern(self, option: Dict, pattern: Dict) -> bool:
        """Check if option matches a learned pattern"""
        threshold = 0.1
        matches = 0
        checks = 0

        for key in ['delta', 'gamma', 'theta', 'iv']:
            if key in option and key in pattern:
                checks += 1
                if abs(option[key] - pattern[key]) <= threshold:
                    matches += 1

        return matches / checks > 0.7 if checks > 0 else False

    def determine_option_strategy(self, ticker: str = None) -> str:
        """Determine whether to trade calls or puts based on market analysis"""
        symbol = ticker or self.ticker

        # Get market conditions
        momentum = self.calculate_momentum(symbol)
        volatility = self.calculate_volatility(symbol)
        market_regime = self.get_market_regime(symbol)

        # Get price trends. ~20 calendar days (~14 trading bars) ensures the
        # 3- and 5-bar trend slices always have data, even right after a
        # weekend; a 10-day window could thin to ~6 bars.
        prices = self.get_price_history(symbol, days=20)
        if len(prices) < 5:
            return 'call'  # Default to calls if insufficient data

        # Calculate short and medium term trends
        short_trend = (prices[-1] - prices[-3]) / prices[-3]  # 3-day trend
        medium_trend = (prices[-1] - prices[-5]) / prices[-5]  # 5-day trend

        # Decision logic
        bearish_signals = 0
        bullish_signals = 0

        # Momentum analysis (thresholds env-tunable via SIGNAL_MOMENTUM_*)
        mom_mod = self.signal_momentum_moderate
        mom_strong = self.signal_momentum_strong
        if momentum < -mom_strong:  # Strong negative momentum
            bearish_signals += 2
        elif momentum < -mom_mod:  # Moderate negative momentum
            bearish_signals += 1
        elif momentum > mom_strong:  # Strong positive momentum
            bullish_signals += 2
        elif momentum > mom_mod:  # Moderate positive momentum
            bullish_signals += 1

        # Trend analysis (thresholds env-tunable via SIGNAL_SHORT/MEDIUM_TREND)
        if short_trend < -self.signal_short_trend:  # Short-term downtrend
            bearish_signals += 1
        elif short_trend > self.signal_short_trend:  # Short-term uptrend
            bullish_signals += 1

        if medium_trend < -self.signal_medium_trend:  # Medium-term downtrend
            bearish_signals += 1
        elif medium_trend > self.signal_medium_trend:  # Medium-term uptrend
            bullish_signals += 1

        # Volatility consideration (high vol favors direction plays)
        if volatility > 0.4 and bearish_signals > bullish_signals:
            bearish_signals += 1
        elif volatility > 0.4 and bullish_signals > bearish_signals:
            bullish_signals += 1

        # Market regime consideration
        if market_regime == 'volatile' and bearish_signals > 0:
            bearish_signals += 1  # Volatile markets often favor puts

        # News direction tilt (fail-open): add bull/bear votes from recent
        # headlines for this symbol. No effect when news is unavailable/neutral.
        if self.news_service:
            try:
                from news import news_direction_vote, NewsConfig
                news = self.news_service.get_news(symbol)
                bull, bear = news_direction_vote(news, NewsConfig.from_env())
                if bull or bear:
                    bullish_signals += bull
                    bearish_signals += bear
                    print(f"[NEWS] Direction votes for {symbol}: "
                          f"+{bull} bull / +{bear} bear "
                          f"(score {news.get('score')} {news.get('label')})")
            except Exception as e:
                print(f"[NEWS] direction vote error (ignored): {e}")

        # Phase 3 diagnostics (always computed; only acted on behind flags so
        # default behavior is preserved).
        total_signals = bullish_signals + bearish_signals
        signal_margin = abs(bullish_signals - bearish_signals)
        self.last_skip_reason = None

        # Make decision
        if bearish_signals > bullish_signals and bearish_signals >= 2:
            strategy = 'put'
        else:
            strategy = 'call'  # Default to calls unless strong bearish signals

        # Phase 3 (1): weak/flat-signal SKIP. OFF by default. When enabled, refuse
        # to trade rather than default to a low-conviction CALL when either too
        # few directional signals fired or the bull/bear tallies are tied.
        if self.use_skip_on_weak_signal:
            if total_signals < self.min_direction_signals:
                self.last_skip_reason = (
                    f"below_min_signals ({total_signals} < {self.min_direction_signals})")
                strategy = 'skip'
            elif bullish_signals == bearish_signals:
                self.last_skip_reason = (
                    f"flat_signal (bull {bullish_signals} == bear {bearish_signals})")
                strategy = 'skip'

        # Phase 3 (2): conviction/confidence used downstream for sizing. Default
        # (flag off) is the winning side's signal count — identical to before.
        # Normalized mode discounts the margin by the agreement ratio so weak or
        # duplicated signals can't inflate size; a tie/empty tally yields 0.
        if strategy == 'skip':
            confidence = 0
        elif self.use_normalized_confidence:
            confidence = self._normalized_confidence(
                bullish_signals, bearish_signals, strategy)
        else:
            confidence = bearish_signals if strategy == 'put' else bullish_signals

        # Phase C (Oracle 2.1): chase/extension guard + repricing tilt. The
        # diagnostics are ALWAYS computed (cheap, from data already here) and
        # recorded on self for observability; they only ADJUST conviction when
        # their flag is on, so default behavior is byte-identical. Direction is
        # NEVER flipped here — only the sizing conviction is nudged. Fail-open.
        self.last_extension = None
        self.last_repricing = None
        if strategy in ('put', 'call'):
            try:
                # 3-trading-day 1-sigma expected move (matches the 3-bar
                # short_trend lookback), in percent, from annualized vol.
                em3 = volatility * math.sqrt(3.0 / 252.0) * 100.0
                recent = short_trend * 100.0
                from oracle.extension import detect_extension
                from oracle.repricing import detect_repricing
                ext = detect_extension(recent, em3, strategy,
                                       chase_ratio=self.extension_chase_ratio)
                rep = detect_repricing(recent, em3, strategy)
                self.last_extension = ext
                self.last_repricing = rep
                if self.enable_extension_guard and ext.get('extended'):
                    prev = confidence
                    confidence = max(0, confidence - self.extension_conv_penalty)
                    print(f"[EXTENSION] chase guard {symbol}: "
                          f"ratio={ext.get('extension_ratio')} "
                          f"conviction {prev}->{confidence}")
                if self.enable_repricing_tilt and rep.get('opportunity'):
                    prev = confidence
                    confidence = confidence + self.repricing_conv_bonus
                    print(f"[REPRICING] pullback tilt {symbol}: "
                          f"ratio={rep.get('pullback_ratio')} "
                          f"conviction {prev}->{confidence}")
            except Exception as e:
                print(f"[EXTENSION] diagnostic error (ignored): {e}")

        self.last_signal_strength = confidence

        # Phase D (Oracle 2.1): conviction fold. ALWAYS computed (cheap) and
        # recorded on self for observability/leaderboard; it only drives sizing
        # when ENABLE_CONVICTION_SIZING is on (consumed in place_order_with_stops)
        # so default behavior is byte-identical. Direction is an INPUT here — the
        # engine only measures agreement with the already-chosen side. Only the
        # subset available before the order is folded (rule confidence + the
        # chase/pullback flags); the full slate is folded in evidence_context.
        self.last_conviction = None
        if strategy in ('put', 'call'):
            try:
                from oracle.conviction import compute_conviction
                denom = float(self.conf_very_high_signals) or 4.0
                base = max(0.0, min(1.0, float(confidence) / denom))
                comp = {
                    "base": base,
                    "extended": (self.last_extension or {}).get("extended"),
                    "opportunity": (self.last_repricing or {}).get("opportunity"),
                }
                self.last_conviction = compute_conviction(
                    comp, direction=strategy,
                    extension_penalty=self.conviction_extension_penalty,
                    repricing_bonus=self.conviction_repricing_bonus,
                    skip_below=self.conviction_skip_below)
            except Exception as e:
                print(f"[CONVICTION] diagnostic error (ignored): {e}")

        # Phase 3 (5): structured logging of the decision inputs.
        print(f"[STRATEGY] Analysis for {symbol}:")
        print(f"[STRATEGY] Momentum: {momentum:.3f}, Volatility: {volatility:.1%}")
        print(f"[STRATEGY] Short trend: {short_trend:.2%}, Medium trend: {medium_trend:.2%}")
        print(f"[STRATEGY] bullish_score={bullish_signals} bearish_score={bearish_signals} "
              f"total_signals={total_signals} signal_margin={signal_margin}")
        print(f"[STRATEGY] confidence={confidence} strategy={strategy.upper()}")
        if strategy == 'skip':
            print(f"[STRATEGY] skip_reason={self.last_skip_reason}")

        return strategy

    def _normalized_confidence(self, bullish_signals, bearish_signals, strategy) -> int:
        """Phase 3 normalized confidence (gated by USE_NORMALIZED_CONFIDENCE).

        Returns an integer strength on the SAME scale _confidence_to_quantity
        already consumes, so downstream sizing is unchanged in shape. It folds:
          * signal_margin   = abs(bull - bear)   — the directional lead
          * total_signals   = bull + bear        — how much evidence exists
          * agreement_ratio = winning / total    — how one-sided it is
        The score is the margin discounted by the agreement ratio (rounded), so
        e.g. 4-vs-3 (margin 1, agreement 0.57) collapses to 1 instead of looking
        like very-high conviction. It is capped at the raw winning-side count so
        normalization can only *lower* (never raise) size vs. current behavior.
        A tied/empty tally returns 0 (→ size 0 / skip).
        """
        total = bullish_signals + bearish_signals
        if total <= 0:
            return 0
        margin = abs(bullish_signals - bearish_signals)
        if margin <= 0:
            return 0
        agreement = max(bullish_signals, bearish_signals) / total  # 0.5 .. 1.0
        raw = bearish_signals if strategy == 'put' else bullish_signals
        eff = int(margin * agreement + 0.5)  # round half up
        return max(0, min(eff, raw))

    def _cost_model(self):
        """Lazily build (and cache) the cost model used by the EV gate."""
        if self._phase2_cm is None:
            from cost_model import CostModel, load_cost_config_from_env
            self._phase2_cm = CostModel(load_cost_config_from_env())
        return self._phase2_cm

    def _dte_distance_mult(self, dte) -> float:
        """Score multiplier in [0.8, 1.0]: 1.0 at OPTION_TARGET_DTE, decaying
        with distance across the configured DTE window."""
        target = self.option_target_dte
        span = max(self.option_max_dte - target, target - self.option_min_dte, 1)
        dist = abs(dte - target) / span
        return max(0.8, 1.0 - 0.2 * min(dist, 1.0))

    def _delta_distance_mult(self, delta, target) -> float:
        """Score multiplier in [0.8, 1.0]: 1.0 at the target delta, decaying with
        distance across OPTION_MAX_DELTA_DISTANCE."""
        md = self.option_max_delta_distance or 0.0
        if md <= 0:
            return 1.0
        dist = abs(delta - target) / md
        return max(0.8, 1.0 - 0.2 * min(dist, 1.0))

    def evaluate_contract_phase2(self, *, dte, delta, has_real_delta, strategy,
                                 bid, ask, volume, open_interest,
                                 volume_present=True, oi_present=True):
        """Phase 2 advisory contract gate (pure; no network).

        Returns (reject_reason, score_mult). reject_reason is None when the
        contract passes; otherwise one of: bad_dte, bad_delta, wide_spread,
        negative_ev, low_volume, low_open_interest, missing_liquidity_data.
        score_mult is a preference multiplier (1.0 = no nudge). Every sub-gate is
        OFF unless its env flag is set, so with defaults this returns (None, 1.0)
        and selection is unchanged.
        """
        score_mult = 1.0
        strategy = (strategy or 'call').lower()

        # 1) DTE window + target preference.
        if self.use_dte_targeting and dte is not None:
            if dte < self.option_min_dte or dte > self.option_max_dte:
                return ('bad_dte', 1.0)
            score_mult *= self._dte_distance_mult(dte)

        # 2) Delta targeting. A REAL snapshot delta gates tightly and nudges the
        #    score; a heuristic (moneyness) delta gates on a wider band so
        #    far-OTM/deep-ITM contracts can't slip through ungated when greeks
        #    are missing (~40% of contracts), without trusting the noisier proxy
        #    enough to nudge ranking. OPTION_FALLBACK_DELTA_SLACK<=0 reverts to
        #    real-delta-only gating.
        if self.use_delta_targeting and delta is not None:
            target = (self.option_target_call_delta if strategy == 'call'
                      else self.option_target_put_delta)
            if has_real_delta:
                if abs(delta - target) > self.option_max_delta_distance:
                    return ('bad_delta', 1.0)
                score_mult *= self._delta_distance_mult(delta, target)
            elif self.option_fallback_delta_slack > 0:
                fallback_dist = (self.option_max_delta_distance
                                 * self.option_fallback_delta_slack)
                if abs(delta - target) > fallback_dist:
                    return ('bad_delta', 1.0)

        # 3) Cost / EV gate. Fail-open on any computation error.
        if self.use_cost_ev_gate:
            try:
                b = float(bid or 0.0)
                a = float(ask or 0.0)
                spread_frac = (a - b) / a if a > 0 else 1.0
                if spread_frac > self.max_option_spread_pct:
                    return ('wide_spread', 1.0)
                gross_target_pct = self.base_take_profit * 100.0
                edge = self._cost_model().adjusted_expectancy(
                    gross_target_pct, b, a, qty=1, hold_days=max(0, int(dte or 0)))
                if edge < self.min_post_cost_edge:
                    return ('negative_ev', 1.0)
            except Exception:
                pass  # never block a trade on a broken cost calc

        # 4) Liquidity thresholds.
        if self.use_option_liquidity_filter:
            if not volume_present or not oi_present:
                if self.require_option_liquidity_data:
                    return ('missing_liquidity_data', 1.0)
            else:
                if float(volume or 0) < self.min_option_volume:
                    return ('low_volume', 1.0)
                if float(open_interest or 0) < self.min_option_open_interest:
                    return ('low_open_interest', 1.0)

        return (None, score_mult)

    def select_best_option(self, contracts, current_price, strategy=None):
        """Select best option using enhanced ML scoring with call/put intelligence.

        Args:
            strategy: force 'call' or 'put'. If None, auto-detect via
                determine_option_strategy() (preserves existing behavior).
        """
        # Determine optimal strategy (call or put)
        if strategy:
            strategy = strategy.lower()
        else:
            strategy = self.determine_option_strategy()

        print(f"[STRATEGY] Selected strategy: {strategy.upper()}")
        print(f"[CONTRACTS] Analyzing {len(contracts)} contracts")

        best_option = None
        best_score = -1
        validated_count = 0

        # Phase 1 research capture: collect one row per considered contract so
        # the full candidate group (not just the winner) lands in the ledger.
        # Observe-only and fail-open; _grp stays None when the feature is off
        # so the loop below pays one `is not None` check per append site.
        # getattr-guarded: hermetic tests build traders via __new__.
        _grp = None
        if (getattr(self, 'enable_group_capture', False)
                and getattr(self, 'research_capture', None) is not None):
            _grp = []
        _grp_skips = {'wrong_type_or_moneyness': 0}

        # News ranking nudge (fail-open): fetch once for this underlying and
        # precompute a multiplier that boosts contracts aligned with bullish/
        # bearish coverage and trims those against it. 1.0 when unavailable.
        news_mult = 1.0
        if self.news_service:
            try:
                from news import news_score_multiplier, NewsConfig
                news = self.news_service.get_news(self.ticker)
                news_mult = news_score_multiplier(news, strategy, NewsConfig.from_env())
                if news_mult != 1.0:
                    print(f"[NEWS] Ranking multiplier x{news_mult:.3f} for "
                          f"{self.ticker} {strategy.upper()} "
                          f"(score {news.get('score')} {news.get('label')})")
            except Exception as e:
                print(f"[NEWS] ranking error (ignored): {e}")

        # Batched market-data prefetch (rate-limit fix). Price the whole chain
        # in one (chunked) request instead of a quote+snapshot call per strike;
        # the per-strike pattern made a 50+ symbol scan take 15-20 min and set
        # off HTTP 429 storms. Snapshots are only pulled when real-greeks or
        # delta targeting need them. Fail-open: a symbol missing from a map
        # falls through the same "no quote -> skip" / heuristic-fallback paths.
        chain_symbols = [c['symbol'] for c in contracts if not c.get('mock', False)]
        quote_map = self.get_option_prices(chain_symbols) if chain_symbols else {}
        snap_map = {}
        if chain_symbols and (self.use_real_greeks or self.use_delta_targeting):
            snap_map = self.get_option_snapshots(chain_symbols)

        for contract in contracts:
            strike = float(contract['strike_price'])
            contract_type = contract.get('type', 'call').lower()
            expiration = contract['expiration_date']

            # Filter by strategy and moneyness
            if strategy == 'call':
                # For calls, prefer ITM or near-the-money
                if strike > current_price * 1.05:  # Skip far OTM calls
                    _grp_skips['wrong_type_or_moneyness'] += 1
                    continue
                if contract_type != 'call':
                    _grp_skips['wrong_type_or_moneyness'] += 1
                    continue

                # Calculate call-specific metrics
                delta = min(0.95, max(0.05, (current_price - strike) / current_price * 0.7 + 0.5))
                moneyness = (current_price - strike) / strike

            else:  # strategy == 'put'
                # For puts, prefer ITM or near-the-money
                if strike < current_price * 0.95:  # Skip far OTM puts
                    _grp_skips['wrong_type_or_moneyness'] += 1
                    continue
                if contract_type != 'put':
                    _grp_skips['wrong_type_or_moneyness'] += 1
                    continue

                # Calculate put-specific metrics
                delta = min(-0.05, max(-0.95, (strike - current_price) / current_price * 0.7 - 0.5))
                moneyness = (strike - current_price) / strike

            # Validate that this option actually exists by checking if we can get a quote
            option_symbol = contract['symbol']

            # Days-to-expiration for the Phase 2 DTE gate (None if unparseable).
            try:
                dte = (datetime.strptime(expiration, '%Y-%m-%d').date()
                       - datetime.now().date()).days
            except Exception:
                dte = None

            # Get pricing data - either from API or mock Black-Scholes calculation
            ask_price = 0
            bid_price = 0
            spread = 0
            # Track whether liquidity data was actually supplied (vs defaulted)
            # so the Phase 2 liquidity filter can fail-open on missing data.
            volume_present = contract.get('volume') is not None
            oi_present = contract.get('open_interest') is not None
            try:
                volume = float(contract.get('volume', 0) or 0)
            except (TypeError, ValueError):
                volume = 0
            try:
                open_interest = float(contract.get('open_interest', 0) or 0)
            except (TypeError, ValueError):
                open_interest = 0

            if contract.get('mock', False):
                # Use mock Black-Scholes prices
                bid_price = contract.get('mock_bid', 0)
                ask_price = contract.get('mock_ask', 0)
                spread = ask_price - bid_price
                quote_ts = None          # synthetic quote: no observation time
                validated_count += 1
                print(f"[MOCK] ${strike:.2f} {contract_type.upper()} exp {expiration} - Bid: ${bid_price:.2f}, Ask: ${ask_price:.2f} (Black-Scholes)")
            else:
                # Real quote from the batched prefetch (see chain prefetch above)
                option_quote = quote_map.get(option_symbol)
                if not option_quote or option_quote['ask'] <= 0:
                    print(f"[SKIP] No valid quote for {option_symbol} (Strike: ${strike:.2f}, Exp: {expiration})")
                    if _grp is not None:
                        _grp.append({'symbol': option_symbol,
                                     'skip_reason': 'no_quote', 'dte': dte})
                    continue

                ask_price = option_quote['ask']
                bid_price = option_quote['bid']
                spread = ask_price - bid_price
                quote_ts = option_quote.get('ts')
                spread_pct = (spread / ask_price * 100) if ask_price > 0 else 100

                validated_count += 1
                print(f"[VALIDATED] ${strike:.2f} {contract_type.upper()} exp {expiration} - Bid: ${bid_price:.2f}, Ask: ${ask_price:.2f}, Vol: {volume}, OI: {open_interest}")

                # Skip options whose spread is wider than the configured max.
                if spread_pct > self.max_spread_pct:
                    print(f"[SKIP] Spread too wide: {spread_pct:.1f}% "
                          f"(max {self.max_spread_pct:.0f}%)")
                    if _grp is not None:
                        _grp.append({'symbol': option_symbol,
                                     'skip_reason': 'spread_too_wide',
                                     'bid': bid_price, 'ask': ask_price,
                                     'quote_ts': quote_ts, 'dte': dte})
                    continue

            # Budget filter: skip contracts whose per-contract cost exceeds the
            # max budget for a single trade. Keeps selection consistent with the
            # budget enforced later in place_order_with_stops (smart_trader.py).
            contract_cost = ask_price * 100
            if ask_price > 0 and contract_cost > self.max_budget_per_trade:
                print(f"[SKIP] ${strike:.2f} {contract_type.upper()} exp {expiration} - cost ${contract_cost:.2f} exceeds budget ${self.max_budget_per_trade:.2f}")
                if _grp is not None:
                    _grp.append({'symbol': option_symbol,
                                 'skip_reason': 'over_budget',
                                 'bid': bid_price, 'ask': ask_price,
                                 'quote_ts': quote_ts, 'dte': dte})
                continue

            # Calculate option metrics. delta/gamma/theta/vega/iv start as
            # heuristic fallbacks; when USE_REAL_GREEKS is on they're overridden
            # below with live Alpaca snapshot values where available.
            option_data = {
                'symbol': contract['symbol'],
                'underlying': self.ticker,
                'strike': strike,
                'expiration': contract['expiration_date'],
                'type': strategy,
                'delta': delta,
                'gamma': 0.01,
                'theta': -0.05,
                'vega': 0.10,
                'iv': 0.25,
                'moneyness': abs(moneyness),
                'mock': contract.get('mock', False),
                'ask': ask_price,
                'bid': bid_price,
                'spread': spread,
                'volume': volume,
                'open_interest': open_interest
            }

            # Wire real Greeks/IV from the Alpaca options snapshot (opt-in,
            # fail-open). Fetched when USE_REAL_GREEKS overrides scoring inputs OR
            # when USE_DELTA_TARGETING needs a real delta to gate on. Only the
            # fields the snapshot returns are used; missing ones keep fallbacks.
            snap_greeks = {}
            if (self.use_real_greeks or self.use_delta_targeting) and not contract.get('mock', False):
                snap_greeks = snap_map.get(option_symbol, {})
                if self.use_real_greeks:
                    log = self._apply_real_greeks(option_data, snap_greeks)
                    print(f"[GREEKS] {self.ticker} {option_symbol} {log}")
            has_real_delta = isinstance(snap_greeks.get('delta'), (int, float))
            gate_delta = snap_greeks['delta'] if has_real_delta else option_data['delta']

            # Phase 5: per-field evidence labels. Quality reflects what is
            # actually IN option_data — broker labels only when USE_REAL_GREEKS
            # applied the snapshot override; otherwise everything is 'fallback'
            # even if a snapshot was fetched for delta gating. quote_ts is the
            # observed quote timestamp (None for mock/synthetic quotes).
            option_data['greeks_quality'] = self._greeks_quality(
                snap_greeks if self.use_real_greeks else {})
            option_data['quote_ts'] = quote_ts

            # Phase 2 contract gate (DTE / delta / cost-EV / liquidity). All
            # sub-gates are off by default -> (None, 1.0). A rejection logs the
            # reason and skips the contract; otherwise score_mult nudges ranking.
            reject_reason, phase2_mult = self.evaluate_contract_phase2(
                dte=dte, delta=gate_delta, has_real_delta=has_real_delta,
                strategy=strategy, bid=bid_price, ask=ask_price,
                volume=volume, open_interest=open_interest,
                volume_present=volume_present, oi_present=oi_present)
            if reject_reason:
                print(f"[REJECT] {option_symbol} reason={reject_reason}")
                if _grp is not None:
                    _grp.append({
                        'symbol': option_symbol,
                        'skip_reason': f'phase2:{reject_reason}',
                        'bid': bid_price, 'ask': ask_price,
                        'quote_ts': quote_ts, 'dte': dte,
                        'greeks': {k: option_data.get(k) for k in
                                   ('delta', 'gamma', 'theta', 'vega', 'iv')},
                    })
                continue

            # Calculate base score
            score = self.calculate_option_score(option_data)

            # Boost score for strategy alignment
            if contract_type == strategy:
                score *= 1.1  # 10% boost for matching strategy

            # News ranking nudge (fail-open; 1.0 when news unavailable)
            score *= news_mult

            # Phase 2 target preference (1.0 unless DTE/delta targeting is on)
            score *= phase2_mult

            # Add liquidity scoring (critical for real trading)
            if not contract.get('mock', False):
                # Volume scoring (max 15 points)
                if volume > 100:
                    volume_score = min(15, volume / 100)
                else:
                    volume_score = volume / 10  # Penalize low volume

                # Open interest scoring (max 15 points)
                if open_interest > 100:
                    oi_score = min(15, open_interest / 100)
                else:
                    oi_score = open_interest / 10  # Penalize low OI

                # Spread scoring (tighter spread = higher score, max 10 points)
                spread_score = max(0, 10 - spread_pct)

                liquidity_score = volume_score + oi_score + spread_score
                score += liquidity_score

                print(f"[LIQUIDITY] Vol: {volume_score:.1f}, OI: {oi_score:.1f}, Spread: {spread_score:.1f} = Total: {liquidity_score:.1f}")

            if _grp is not None:
                _grp.append({
                    'symbol': option_symbol, 'score': score,
                    'bid': bid_price, 'ask': ask_price, 'dte': dte,
                    'quote_ts': quote_ts,
                    'greeks': {k: option_data.get(k) for k in
                               ('delta', 'gamma', 'theta', 'vega', 'iv')},
                    'skip_reason': None,
                })

            if score > best_score:
                best_score = score
                best_option = option_data
                best_option['score'] = score
                best_option['strategy_type'] = strategy

        print(f"[VALIDATION] {validated_count} contracts validated with real quotes")

        if best_option:
            # Carry the directional conviction (signal strength) onto the chosen
            # option so place_order_with_stops can size the position by confidence.
            best_option['confidence'] = self.last_signal_strength
            # Phase D: carry the folded conviction stamp too (used for sizing
            # only when ENABLE_CONVICTION_SIZING is on; otherwise informational).
            best_option['conviction'] = getattr(self, 'last_conviction', None)

        # Phase 1 research: persist the full candidate group (fail-open, off
        # the order path). Stamps scan/group/candidate IDs onto the winner so
        # the accepted-candidate capture and gate verdicts join to the group.
        if _grp is not None and best_option is not None and _grp:
            try:
                self._record_candidate_group(
                    _grp, _grp_skips, best_option, strategy, current_price)
            except Exception as e:
                print(f"[GROUP-CAPTURE] record error (ignored): {e}")

        if best_option and not best_option.get('mock', False):
            print(f"[BEST OPTION] Strike: ${best_option['strike']:.2f} {best_option['type'].upper()}")
            print(f"[BEST OPTION] Expiration: {best_option['expiration']}")
            print(f"[BEST OPTION] Score: {best_option['score']:.2f}")

        return best_option

    def _record_candidate_group(self, rows, skip_counts, best_option,
                                strategy, current_price):
        """Write the full candidate group to the research ledger (Phase 1).

        Marks the winner row, stamps the deterministic scan/group/candidate
        IDs onto the selected option (harvested later by _candidate_extra so
        the accepted-candidate snapshot and gate verdicts link back to the
        group), then hands the rows to the fail-open capture hook. The caller
        wraps this in try/except -- an error here can never affect selection
        or the order path.
        """
        import research_capture as _rc
        best_symbol = best_option.get('symbol')
        for row in rows:
            row['selected'] = (row.get('symbol') == best_symbol
                               and row.get('skip_reason') is None)
        scan_id = getattr(self, 'current_scan_id', None)
        symbols = [r.get('symbol') for r in rows]
        gid = _rc.group_id_for(scan_id, self.ticker, strategy, symbols)
        best_option['scan_id'] = scan_id
        best_option['group_id'] = gid
        best_option['candidate_id'] = _rc.candidate_id_for(gid, best_symbol)
        try:
            intended_qty = self._confidence_to_quantity(
                self.last_signal_strength)
        except Exception:
            intended_qty = None
        self.research_capture.on_candidate_group(
            scan_id=scan_id,
            underlying=self.ticker,
            direction=strategy,
            rows=rows,
            underlying_price=current_price,
            skip_counts={k: v for k, v in (skip_counts or {}).items() if v},
            intended_qty=intended_qty,
            risk_budget=getattr(self, 'max_budget_per_trade', None),
            max_rows=getattr(self, 'group_capture_max', 60))

    def _confidence_to_quantity(self, strength) -> int:
        """Map a directional signal strength to a contract count.

        very high (>= conf_very_high_signals) -> 3 contracts
        high      (>= conf_high_signals)      -> 2 contracts
        regular   (otherwise)                 -> 1 contract

        Phase 3 sizing safety: only when USE_NORMALIZED_CONFIDENCE is on can a
        collapsed confidence (<= 0) size to 0 contracts (skip). In default mode
        the floor stays at 1, so existing behavior is unchanged.
        """
        try:
            s = int(strength)
        except (TypeError, ValueError):
            return 1
        if self.use_normalized_confidence and s <= 0:
            return 0
        if s >= self.conf_very_high_signals:
            return 3
        if s >= self.conf_high_signals:
            return 2
        return 1

    def _capture_gate_error_reject(self, gate, exc, option, underlying_symbol,
                                   bid_price, current_option_price,
                                   order_quantity, dynamic_levels):
        """Record a gate evaluation error as a rejected candidate.

        Writes '<gate>:evaluation_error' to the research ledger so fail-closed
        blocks are distinguishable from rule-based blocks in later analysis.
        Fail-open on capture problems: the block decision is already made by
        the caller and a ledger error must never change it.
        """
        if not getattr(self, 'research_capture', None):
            return
        try:
            self.research_capture.on_candidate(
                decision_id=None, accepted=False,
                reject_code=f'{gate}:evaluation_error',
                symbol=(option or {}).get('symbol'),
                underlying=underlying_symbol,
                quote={'bid': bid_price,
                       'ask': (current_option_price or {}).get('ask')},
                direction=((option or {}).get('type') or '').upper(),
                score=(option or {}).get('score'),
                sizing={'qty': order_quantity},
                dynamic_levels=dynamic_levels,
                extra={'error': str(exc)})
        except Exception:
            pass

    def _ev_entry_gate_allows(self, option, underlying_symbol, dynamic_levels,
                              entry_price, order_quantity, bid_price,
                              current_option_price):
        """EV entry gate (USE_EV_ENTRY_GATE). True = proceed, False = block.

        Computes the frozen entry-time belief on the pre-trade quote and blocks
        entries whose expected value per dollar at risk is below the floor.
        Exception policy: fail-CLOSED -- an evaluation error blocks the NEW
        entry and is captured as 'ev_gate:evaluation_error'. EV_GATE_FAIL_OPEN=1
        restores the legacy swallow-and-proceed behavior. Exit management is
        unaffected: this runs only in the pre-submission entry path.
        """
        try:
            from entry_ev_stamp import compute_entry_stamp
            gate_stamp = compute_entry_stamp(
                option, dynamic_levels, entry_price, order_quantity,
                bid=bid_price, ask=current_option_price['ask'])
            evpdr = gate_stamp.get('ev_per_dollar_risk') if gate_stamp else None
            if evpdr is not None:
                print(f"[EV GATE] ev/$risk={evpdr:+.4f} "
                      f"floor={self.min_ev_per_dollar_risk:+.4f} "
                      f"(EV ${gate_stamp['expected_value']:+.2f} "
                      f"POP {gate_stamp['probability_of_profit']:.0%})")
                if evpdr < self.min_ev_per_dollar_risk:
                    print(f"[EV GATE] BLOCKED: ev/$risk {evpdr:+.4f} "
                          f"below floor {self.min_ev_per_dollar_risk:+.4f}")
                    self.last_block_reason = (
                        f"EV gate: expected value per dollar at risk "
                        f"({evpdr:+.4f}) is below the floor "
                        f"({self.min_ev_per_dollar_risk:+.4f})")
                    # Research ledger (flag-gated, fail-open): rejected
                    # candidate with a machine-readable reason code.
                    if getattr(self, 'research_capture', None):
                        try:
                            self.research_capture.on_candidate(
                                decision_id=None, accepted=False,
                                reject_code='ev_gate:ev_per_dollar_risk_below_floor',
                                symbol=option.get('symbol'),
                                underlying=underlying_symbol,
                                quote={'bid': bid_price,
                                       'ask': current_option_price.get('ask')},
                                direction=(option.get('type') or '').upper(),
                                score=option.get('score'),
                                p_win=gate_stamp.get('probability_of_profit'),
                                ev=gate_stamp.get('expected_value'),
                                sizing={'qty': order_quantity},
                                dynamic_levels=dynamic_levels,
                                extra={'ev_per_dollar_risk': evpdr,
                                       'floor': self.min_ev_per_dollar_risk,
                                       **(self._candidate_extra(option) or {})})
                        except Exception:
                            pass
                    return False
            return True
        except Exception as e:
            if getattr(self, 'ev_gate_fail_open', False):
                print(f"[EV GATE] error (ignored, fail-open): {e}")
                return True
            print(f"[EV GATE] error -> BLOCK (fail-closed): {e}")
            self.last_block_reason = f"EV gate evaluation error: {e}"
            self._capture_gate_error_reject(
                'ev_gate', e, option, underlying_symbol, bid_price,
                current_option_price, order_quantity, dynamic_levels)
            return False

    def _profitability_gate_allows(self, option, underlying_symbol,
                                   dynamic_levels, entry_price, order_quantity,
                                   bid_price, current_option_price):
        """Profitability gate (USE_PROFITABILITY_GATE). True = proceed/dry-run,
        False = block.

        The realized-edge rule set: signal strength, POP, EV, EV/$risk, Oracle
        no-trade mass and agreement are checked before the order is submitted.
        Dry-run mode logs would-block without vetoing (including on evaluation
        errors). Exception policy when ENFORCING: fail-CLOSED -- an evaluation
        error blocks the NEW entry and is captured as
        'profit_gate:evaluation_error'. PROFITABILITY_GATE_FAIL_OPEN=1 restores
        the legacy swallow-and-proceed behavior. Exit management is unaffected:
        this runs only in the pre-submission entry path.
        """
        try:
            from profitability_validator import validate_trade
            try:
                from rh_price_book import get_order_book_imbalance
                book = get_order_book_imbalance(underlying_symbol) or {}
                ob_imb = (book.get('orderbook_imbalance')
                          if isinstance(book, dict) else None)
            except Exception:
                ob_imb = None

            gate_stamp = {}
            try:
                from entry_ev_stamp import compute_entry_stamp
                gate_stamp = compute_entry_stamp(
                    option, dynamic_levels, entry_price, order_quantity,
                    bid=bid_price, ask=current_option_price['ask']) or {}
            except Exception:
                gate_stamp = {}

            oracle_probability = {}
            if isinstance(option.get('oracle_probability'), dict):
                oracle_probability = option['oracle_probability']
            elif getattr(self, 'use_oracle_trade_gate', False):
                try:
                    import oracle_intelligence_reports as oir
                    gate_ctx = self._build_evidence_ctx(
                        underlying_symbol, option, dynamic_levels)
                    head = oir.compute_oracle_explain(
                        underlying_symbol, ctx=gate_ctx)
                    oracle_probability = ((head or {}).get('probability') or {})
                except Exception:
                    oracle_probability = {}

            candidate = {
                'symbol': option['symbol'],
                'direction': option.get('type'),
                'side': option.get('type'),
                'intended_side': option.get('type'),
                'option': {
                    'type': option.get('type'),
                    'confidence': option.get('confidence', self.last_signal_strength),
                },
                'entry_stamp': {
                    'probability_of_profit': gate_stamp.get('probability_of_profit'),
                    'expected_value': gate_stamp.get('expected_value'),
                    'ev_per_dollar_risk': gate_stamp.get('ev_per_dollar_risk'),
                },
                'oracle_probability': oracle_probability,
                'robinhood_book': {'orderbook_imbalance': ob_imb},
            }
            verdict = validate_trade(candidate, self.profitability_gate_rules)
            print(f"[PROFIT GATE] signal={candidate['option'].get('confidence')} "
                  f"POP={verdict['summary'].get('probability_of_profit')} "
                  f"EV={verdict['summary'].get('expected_value')} "
                  f"EV/$risk={verdict['summary'].get('ev_per_dollar_risk')} "
                  f"P(no-trade)={verdict['summary'].get('p_no_trade')} "
                  f"agree={verdict['summary'].get('oracle_agreement')} "
                  f"-> {'ALLOW' if verdict['pass'] else 'BLOCK'}")
            # Shadow-record the Robinhood book observation alongside the
            # gate verdict (recording only; cannot affect the verdict).
            # Default OFF via ENABLE_ORDERBOOK_SHADOW.
            if ob_imb is not None and getattr(self, 'enable_orderbook_shadow', False):
                try:
                    import json as _json
                    from datetime import datetime as _dt, timezone as _tz
                    _row = {
                        'type': 'orderbook_shadow',
                        'recorded_at': _dt.now(_tz.utc).isoformat(),
                        'symbol': underlying_symbol,
                        'option_symbol': option.get('symbol'),
                        'side': option.get('type'),
                        'book': book if isinstance(book, dict) else
                                {'orderbook_imbalance': ob_imb},
                        'would_block_weak': abs(ob_imb) < 0.05,
                        'veto_active': bool(
                            self.profitability_gate_rules.get(
                                'orderbook_veto', True)),
                        'gate_pass': verdict['pass'],
                        'gate_reasons': verdict['reasons'],
                        'summary': verdict['summary'],
                    }
                    with open('orderbook_shadow.jsonl', 'a',
                              encoding='utf-8') as _fh:
                        _fh.write(_json.dumps(_row, default=str) + '\n')
                except Exception as _exc:
                    print(f"[OB SHADOW] append ignored: {_exc}")
            if not verdict['pass']:
                reason = '; '.join(verdict['reasons']) or 'profitability rule set failed'
                if getattr(self, 'profitability_gate_dryrun', False):
                    print(f"[PROFIT GATE] would-block: {reason}")
                else:
                    self.last_block_reason = f"profitability gate: {reason}"
                    # Research ledger (flag-gated, fail-open): rejected
                    # candidate with a machine-readable reason code.
                    if getattr(self, 'research_capture', None):
                        try:
                            _s = verdict.get('summary') or {}
                            self.research_capture.on_candidate(
                                decision_id=None, accepted=False,
                                reject_code=f'profit_gate:{reason}',
                                symbol=option.get('symbol'),
                                underlying=underlying_symbol,
                                quote={'bid': bid_price,
                                       'ask': current_option_price.get('ask')},
                                direction=(option.get('type') or '').upper(),
                                score=option.get('score'),
                                p_win=_s.get('probability_of_profit'),
                                ev=_s.get('expected_value'),
                                sizing={'qty': order_quantity},
                                dynamic_levels=dynamic_levels,
                                extra={'ev_per_dollar_risk':
                                           _s.get('ev_per_dollar_risk'),
                                       'orderbook_imbalance': ob_imb,
                                       **(self._candidate_extra(option) or {})})
                        except Exception:
                            pass
                    return False
            return True
        except Exception as e:
            if getattr(self, 'profitability_gate_dryrun', False):
                print(f"[PROFIT GATE] error (dry-run, ignored): {e}")
                return True
            if getattr(self, 'profitability_gate_fail_open', False):
                print(f"[PROFIT GATE] error (ignored, fail-open): {e}")
                return True
            print(f"[PROFIT GATE] error -> BLOCK (fail-closed): {e}")
            self.last_block_reason = f"profitability gate evaluation error: {e}"
            self._capture_gate_error_reject(
                'profit_gate', e, option, underlying_symbol, bid_price,
                current_option_price, order_quantity, dynamic_levels)
            return False

    def place_order_with_stops(self, option: Dict, quantity: int = None):
        """Place order with dynamic stop loss and take profit.

        On a no-op/blocked entry this returns None and records a human-readable
        cause in ``self.last_block_reason`` so callers (e.g. the Telegram bot)
        can surface the actual reason instead of a generic message.
        """
        # Sizing: an explicit quantity (e.g. a manual Telegram trade) is always
        # honored. When the caller passes no quantity (the automated screener),
        # size by directional conviction carried on the option.
        if quantity is not None:
            order_quantity = quantity
        else:
            strength = option.get('confidence', self.last_signal_strength)
            order_quantity = self._confidence_to_quantity(strength)
            tier = {3: "very high", 2: "high", 1: "regular", 0: "skip"}.get(order_quantity, "regular")
            print(f"[SIZE] conviction {strength} -> {order_quantity} contract(s) ({tier})")
            # Phase D: conviction-based sizing (flag-gated, default OFF). When on,
            # size from the folded conviction ladder (oracle/conviction.py)
            # instead of the crude signal-count step function. Fail-open: a
            # missing/None conviction leaves the legacy size untouched.
            if getattr(self, 'enable_conviction_sizing', False):
                conv = option.get('conviction') or getattr(
                    self, 'last_conviction', None)
                if isinstance(conv, dict) and conv.get('contracts') is not None:
                    prev = order_quantity
                    order_quantity = int(conv['contracts'])
                    print(f"[CONVICTION] sizing {option.get('symbol')}: "
                          f"score={conv.get('conviction')} "
                          f"tier={conv.get('tier')} "
                          f"contracts {prev}->{order_quantity}")
        self.last_block_reason = None

        # Phase 3 sizing safety: a confidence that collapses to 0 contracts is a
        # NO_TRADE — skip rather than place a non-positive-size order. Only
        # reachable with USE_NORMALIZED_CONFIDENCE on (default sizing floors at 1).
        if order_quantity is not None and order_quantity <= 0:
            print(f"[SIZE] confidence too weak to size ({order_quantity}); skipping entry")
            self.last_block_reason = "signal confidence too weak to size a position"
            return None

        # Duplicate-order guard: never stack a second position/order on the same
        # contract. Fail-closed if broker positions/orders can't be verified.
        option_symbol = option['symbol']
        if self._has_open_or_pending(option_symbol):
            print(f"[DUP] Open position/order already exists for {option_symbol}; skipping.")
            self.last_block_reason = "an open position or pending order already exists for this contract"
            return None

        # Calculate dynamic levels based on market conditions
        underlying_symbol = option.get('underlying', self.ticker)
        dynamic_levels = self.calculate_dynamic_levels(underlying_symbol)

        print(f"[DYNAMIC LEVELS] Market Regime: {dynamic_levels['market_regime']}")
        print(f"[DYNAMIC LEVELS] Volatility: {dynamic_levels['volatility']:.2%}")
        print(f"[DYNAMIC LEVELS] Momentum: {dynamic_levels['momentum']:.2%}")
        print(f"[DYNAMIC LEVELS] Stop Loss: {dynamic_levels['stop_loss_percent']:.2%}")
        print(f"[DYNAMIC LEVELS] Take Profit: {dynamic_levels['take_profit_percent']:.2%}")

        # Get current option price before placing order
        option_symbol = option['symbol']
        current_option_price = self.get_option_price(option_symbol)

        if not current_option_price:
            print(f"[ERROR] Cannot get current price for option {option_symbol}")
            self.last_block_reason = "could not get a current quote for the contract (untradeable or no market data)"
            return None

        entry_price = current_option_price['ask']
        bid_price = current_option_price['bid']

        print(f"[OPTION PRICE] Bid: ${bid_price:.2f}, Ask: ${entry_price:.2f}")

        # Validate price is reasonable
        if entry_price <= 0:
            print(f"[ERROR] Invalid option price: ${entry_price}")
            self.last_block_reason = f"the contract returned an invalid ask price (${entry_price})"
            return None

        # Stale-quote guard: never trade on an out-of-date quote. Fail-closed:
        # a missing/unparseable timestamp is treated as stale.
        if not self._quote_is_fresh(current_option_price):
            print(f"[STALE] Entry quote for {option_symbol} is stale/unverifiable "
                  f"(ts={current_option_price.get('ts')}, "
                  f"max_age={self.quote_max_age_sec}s); skipping.")
            self.last_block_reason = "the entry quote was stale/unverifiable (skipped for safety)"
            return None

        # Pre-registered entry cost gate (COST_GATE_EXPERIMENT.md): evaluated
        # on the same freshest quote that prices the entry. OFF by default;
        # a block is recorded via the scheduler's blocked-decision path.
        from entry_cost_gate import GATE_PREFIX, evaluate_entry_cost_gate
        _gate_reason = evaluate_entry_cost_gate(current_option_price,
                                                self.entry_cost_gate)
        if _gate_reason is not None:
            print(f"[COST GATE] {option_symbol} blocked: {_gate_reason}")
            self.last_block_reason = f"{GATE_PREFIX}:{_gate_reason}"
            return None

        # Calculate total cost
        total_cost = entry_price * 100 * order_quantity
        print(f"[COST] Total cost for {order_quantity} contract(s): ${total_cost:.2f}")

        # Check if within budget
        if total_cost > self.max_budget_per_trade:
            print(f"[WARNING] Cost ${total_cost:.2f} exceeds budget ${self.max_budget_per_trade:.2f}")
            # Adjust quantity to fit budget
            order_quantity = int(self.max_budget_per_trade / (entry_price * 100))
            if order_quantity < 1:
                print(f"[ERROR] Cannot afford even 1 contract at ${entry_price:.2f}")
                self.last_block_reason = (f"one contract costs ${entry_price * 100:.2f}, over the "
                                          f"${self.max_budget_per_trade:.2f} per-trade budget")
                return None
            total_cost = entry_price * 100 * order_quantity
            print(f"[ADJUSTED] New quantity: {order_quantity} contract(s), cost: ${total_cost:.2f}")

        # Sentiment risk filter (fail-open): scale size down in fearful/euphoric
        # markets and block aggressive entries during Extreme Fear. Never crashes.
        if self.sentiment_service:
            try:
                from sentiment import adjust_trade_risk_by_sentiment, summarize_for_log
                sentiment = self.sentiment_service.get_sentiment()
                print(f"[SENTIMENT] {summarize_for_log(sentiment)}")
                decision = adjust_trade_risk_by_sentiment(
                    {'size': order_quantity,
                     'confidence': dynamic_levels.get('confidence'),
                     'direction': option.get('type')},
                    sentiment,
                )
                print(f"[SENTIMENT] {decision['reason']}")
                if not decision['allowed']:
                    print("[SENTIMENT] Trade blocked by sentiment filter")
                    self.last_block_reason = f"sentiment filter: {decision['reason']}"
                    return None
                if decision['adjusted_size'] != order_quantity:
                    order_quantity = decision['adjusted_size']
                    total_cost = entry_price * 100 * order_quantity
                    print(f"[SENTIMENT] Adjusted quantity: {order_quantity} "
                          f"contract(s), cost: ${total_cost:.2f}")
            except Exception as e:
                print(f"[SENTIMENT] filter error (ignored): {e}")

        # News gate (fail-open): block or shrink an entry when recent headlines
        # strongly OPPOSE the trade direction. Mirrors the sentiment gate above.
        if self.news_service:
            try:
                from news import adjust_trade_by_news, summarize_for_log, NewsConfig
                news = self.news_service.get_news(self.ticker)
                print(f"[NEWS] {summarize_for_log(news)}")
                decision = adjust_trade_by_news(
                    {'size': order_quantity,
                     'confidence': dynamic_levels.get('confidence'),
                     'direction': option.get('type')},
                    news, NewsConfig.from_env(),
                )
                print(f"[NEWS] {decision['reason']}")
                if not decision['allowed']:
                    print("[NEWS] Trade blocked by news filter")
                    self.last_block_reason = f"news filter: {decision['reason']}"
                    return None
                if decision['adjusted_size'] != order_quantity:
                    order_quantity = decision['adjusted_size']
                    total_cost = entry_price * 100 * order_quantity
                    print(f"[NEWS] Adjusted quantity: {order_quantity} "
                          f"contract(s), cost: ${total_cost:.2f}")
            except Exception as e:
                print(f"[NEWS] gate error (ignored): {e}")

        # Low-IV regime size throttle (opt-in, fail-open): on a calm/low
        # realized-vol underlying, scale the order size down (floored at 1). A
        # no-op for the current qty=1 sizing, but it bites once conviction
        # sizing grows. The scheduler-side cap reduction is the lever that
        # actually reduces position count today; this keeps both levers wired.
        if getattr(self, 'use_low_iv_filter', False) and order_quantity > 1:
            try:
                import low_iv_filter
                rvol = self.calculate_volatility(self.ticker)
                if low_iv_filter.is_low_iv(
                        rvol, getattr(self, 'low_iv_vol_threshold', 0.15)):
                    new_qty = low_iv_filter.adjusted_quantity(
                        order_quantity, True,
                        getattr(self, 'low_iv_size_factor', 0.5))
                    if new_qty != order_quantity:
                        order_quantity = new_qty
                        total_cost = entry_price * 100 * order_quantity
                        print(f"[LOW-IV] realized_vol={rvol:.2f} -> "
                              f"size {order_quantity} contract(s), "
                              f"cost: ${total_cost:.2f}")
            except Exception as e:
                print(f"[LOW-IV] size throttle error (ignored): {e}")

        # ---- Oracle trade gate (Phase F, opt-in, VETO-ONLY, fail-open) -------
        # Turns the Oracle direction head from shadow into a live veto. Runs
        # BEFORE the EV / greek / risk gates and can only ever turn allow->skip
        # (never sizes, flips direction or overrides EV/risk, which still run).
        # Default OFF -> no-op. ORACLE_GATE_DRYRUN logs "would-block" without
        # acting so the block-rate can be observed before enforcement. Any
        # error leaves the trade on its normal path.
        if getattr(self, 'use_oracle_trade_gate', False):
            try:
                import oracle_intelligence_reports as oir
                import oracle_trade_gate as otg
                gate_ctx = self._build_evidence_ctx(
                    underlying_symbol, option, dynamic_levels)
                _coh = getattr(self, 'use_expected_move_coherence', False)
                _emp = gate_ctx.get('expected_move_pct') if _coh else None
                head = oir.compute_oracle_explain(
                    underlying_symbol, ctx=gate_ctx,
                    expected_move_pct=_emp,
                    em_ref_pct=(getattr(self, 'oracle_em_ref_pct', None)
                                if _coh else None))
                prob = (head or {}).get('probability', {}) or {}
                # ---- Oracle 3.0 Upgrade E: adversarial-thesis gating ----------
                # Promote the bounded skeptic from shadow to gate-feeding. When
                # ADVERSARIAL_THESIS_GATING is ON (and the thesis layer enabled),
                # feed the review's adjusted probability into the gate instead of
                # the raw head. The review may only RAISE p_no_trade (capped by
                # THESIS_MAX_NO_TRADE_BOOST) and never flips the leading side, so
                # this stays strictly veto-only. Flag OFF -> raw prob (byte-
                # identical). Any error -> raw prob (fail-open).
                if (getattr(self, 'adversarial_thesis_gating', False) and
                        getattr(self, 'enable_adversarial_thesis', False)):
                    try:
                        from oracle.thesis_debate import (
                            adversarial_review, build_theses)
                        _g_tally = (head or {}).get('tally', {}) or {}
                        _g_theses = build_theses(gate_ctx, _g_tally, prob)
                        _g_review = adversarial_review(
                            _g_theses, prob, tally=_g_tally,
                            max_no_trade_boost=getattr(
                                self, 'thesis_max_no_trade_boost', 0.10))
                        _g_adj = _g_review.adjusted_probability or {}
                        if _g_adj:
                            print(f"[ORACLE GATE] thesis-gated p_no_trade "
                                  f"{prob.get('p_no_trade')}->"
                                  f"{_g_adj.get('p_no_trade')} "
                                  f"boost={_g_review.no_trade_boost:+.3f} "
                                  f"flags={_g_review.flags}")
                            prob = _g_adj
                    except Exception as _ge:
                        print(f"[ORACLE GATE] thesis-gating error "
                              f"(ignored, raw prob): {_ge}")
                verdict = otg.evaluate_oracle_gate(
                    {'probability': prob,
                     'intended_side': option.get('type')},
                    {'ORACLE_MAX_NO_TRADE':
                        getattr(self, 'oracle_max_no_trade', 0.85),
                     'ORACLE_MIN_AGREEMENT':
                        getattr(self, 'oracle_min_agreement', 0.0),
                     'ORACLE_MIN_DIRECTIONAL':
                        getattr(self, 'oracle_min_directional', 0.0)})
                print(f"[ORACLE GATE] P(call) {prob.get('p_call')} "
                      f"P(put) {prob.get('p_put')} "
                      f"P(no-trade) {prob.get('p_no_trade')} -> "
                      f"{'ALLOW' if verdict.get('allow') else 'BLOCK'}: "
                      f"{verdict.get('reason')}")
                if not verdict.get('allow'):
                    if getattr(self, 'oracle_gate_dryrun', False):
                        print(f"[ORACLE GATE] would-block (dry-run): "
                              f"{verdict.get('reason')}")
                    else:
                        self.last_block_reason = (
                            f"Oracle gate: {verdict.get('reason')}")
                        return None
            except Exception as e:
                print(f"[ORACLE GATE] error (ignored): {e}")

        # ---- Oracle 3.0: adversarial thesis (shadow, opt-in, fail-open) -------
        # Builds bull/bear/no-trade theses over the SAME evidence and runs a
        # bounded skeptic that may only RAISE p_no_trade (capped by
        # THESIS_MAX_NO_TRADE_BOOST); it never flips direction or bypasses risk.
        # Shadow-only here: it stamps the theses + review onto the option and
        # logs the adjusted p_no_trade, but does not block. Any error -> no
        # effect (trade proceeds on its normal path).
        if getattr(self, 'enable_adversarial_thesis', False):
            try:
                import oracle_intelligence_reports as oir
                from oracle.thesis_debate import (
                    adversarial_review, build_theses)
                th_ctx = self._build_evidence_ctx(
                    underlying_symbol, option, dynamic_levels)
                th_head = oir.compute_oracle_explain(
                    underlying_symbol, ctx=th_ctx)
                th_tally = (th_head or {}).get('tally', {}) or {}
                th_prob = (th_head or {}).get('probability', {}) or {}
                theses = build_theses(th_ctx, th_tally, th_prob)
                review = adversarial_review(
                    theses, th_prob, tally=th_tally,
                    max_no_trade_boost=getattr(
                        self, 'thesis_max_no_trade_boost', 0.10))
                adj = review.adjusted_probability or {}
                # Upgrade F: semantic trade memory — retrieve prior lessons and
                # attach them to the thesis notes as CONTEXT ONLY. This never
                # touches probabilities, the gate, sizing, or risk; it only
                # enriches the human-readable narrative for observability.
                if getattr(self, 'enable_semantic_trade_memory', False):
                    try:
                        from oracle.trade_memory import retrieve_lessons
                        _tm_filters = {
                            'symbol': underlying_symbol,
                            'sector': (th_ctx or {}).get('sector'),
                            'regime': (th_ctx or {}).get('regime'),
                            'catalyst': (th_ctx or {}).get('catalyst'),
                            'strategy_mode': (th_ctx or {}).get('strategy_mode'),
                        }
                        _tm_filters = {k: v for k, v in _tm_filters.items() if v}
                        _lessons = retrieve_lessons(_tm_filters, limit=3)
                        if _lessons:
                            option['thesis_lessons'] = _lessons
                            _notes = [str(l.get('lesson')) for l in _lessons
                                      if l.get('lesson')]
                            if _notes:
                                review.notes = (
                                    (review.notes + ' | ' if review.notes else '')
                                    + 'lessons: ' + ' | '.join(_notes))
                            print(f"[THESIS] {len(_lessons)} prior lesson(s) "
                                  f"attached (context-only)")
                    except Exception as _tme:
                        print(f"[THESIS] lesson retrieval skipped: {_tme}")
                print(f"[THESIS] BULL "
                      f"{theses.get('bull', {}).get('confidence')} "
                      f"BEAR {theses.get('bear', {}).get('confidence')} "
                      f"NOTR {theses.get('no_trade', {}).get('confidence')} "
                      f"flags={review.flags} "
                      f"boost={review.no_trade_boost:+.3f} "
                      f"p_no_trade {th_prob.get('p_no_trade')}"
                      f"->{adj.get('p_no_trade')} (shadow)")
                option['bull_thesis'] = theses.get('bull')
                option['bear_thesis'] = theses.get('bear')
                option['no_trade_thesis'] = theses.get('no_trade')
                option['thesis_review'] = review.to_dict()
            except Exception as e:
                print(f"[THESIS] error (ignored): {e}")

        # ---- EV entry gate (opt-in, fail-closed on error) ---------------------
        # Runs AFTER sizing so the stamp's premium reflects the final size, and
        # BEFORE the order is sent. Computes the frozen entry-time belief on the
        # pre-trade quote and blocks entries whose expected value per dollar at
        # risk is below the floor. Always logs the value so the floor can be
        # calibrated from live data. Evaluation errors block the new entry
        # (EV_GATE_FAIL_OPEN=1 restores the legacy ignore-and-proceed).
        if getattr(self, 'use_ev_entry_gate', False):
            if not self._ev_entry_gate_allows(
                    option, underlying_symbol, dynamic_levels, entry_price,
                    order_quantity, bid_price, current_option_price):
                return None

        # ---- Profitability gate (hard entry-quality veto) --------------------
        # This is the realized-edge rule set: signal strength, POP, EV, EV/$risk,
        # Oracle no-trade mass and agreement are all checked before the order is
        # submitted. The dry-run mode logs would-block without vetoing. When
        # enforcing, evaluation errors block the new entry
        # (PROFITABILITY_GATE_FAIL_OPEN=1 restores the legacy behavior).
        if getattr(self, 'use_profitability_gate', False):
            if not self._profitability_gate_allows(
                    option, underlying_symbol, dynamic_levels, entry_price,
                    order_quantity, bid_price, current_option_price):
                return None

        # ---- Oracle 3.0: executable EV (opt-in; shadow-first, fail-open) ------
        # Recomputes EV net of realistic execution frictions (crossing the
        # spread + slippage + fill probability + broker/OCC fees) on the
        # entry-time quote. In shadow mode (default ON) it only stamps + logs a
        # 'would-reject'; with shadow OFF a non-positive executable EV that had a
        # positive theoretical EV becomes a veto HERE -- after the EV gate and
        # BEFORE the fail-closed risk engine, so it can only ADD doubt and never
        # overrides hard risk. Any error -> no effect (trade proceeds).
        if getattr(self, 'enable_executable_ev', False):
            try:
                from cost_model import CostModel
                from entry_ev_stamp import compute_entry_stamp
                from oracle.execution.client import Quote
                from oracle.execution.executable_ev import (
                    compute_executable_ev, should_veto_entry)
                from oracle.execution.fill_model import FillModel
                _xstamp = compute_entry_stamp(
                    option, dynamic_levels, entry_price, order_quantity,
                    bid=bid_price, ask=current_option_price['ask'])
                # Executable EV must be fed the GROSS strategy EV: the stamp's
                # 'expected_value' is already NET of its modeled round-trip
                # costs, and compute_executable_ev charges its own execution
                # costs. Passing net here double-charged costs (review fixture:
                # -$3.77 vs +$2.21 charged once). Legacy stamps (< v3) lack the
                # gross field; reconstruct it as net + round_trip_costs.
                _theo = (_xstamp or {}).get('gross_expected_value')
                if _theo is None and _xstamp:
                    _net = _xstamp.get('expected_value')
                    _rt = _xstamp.get('round_trip_costs')
                    _theo = (_net + _rt) if (_net is not None
                                             and _rt is not None) else _net
                _xquote = Quote(option['symbol'], bid=bid_price,
                                ask=current_option_price['ask'])
                # ENABLE_FILL_MODEL OFF -> the conservative default fill model
                # (byte-identical to before). ON -> a fill model calibrated from
                # realized fills; calibration is fail-open + conservative, so a
                # thin ledger degrades to the same default constants.
                if getattr(self, 'enable_fill_model', False):
                    from oracle.execution.fill_model import (
                        calibrated_params_from)
                    _fm = FillModel(calibrated_params_from())
                else:
                    _fm = FillModel()
                xev = compute_executable_ev(
                    option, fair_value=None, quote=_xquote,
                    fill_model=_fm, cost_model=CostModel(),
                    qty=order_quantity, theoretical_ev=_theo)
                _xev_dict = xev.to_dict()
                # Promotion mechanics live in one pure, tested helper: a veto is
                # only ARMED (shadow OFF) on a paper account. On a live account
                # the executable-EV layer stays log-only regardless of the flag
                # -- promotion is paper-first, never live-money.
                _shadow = getattr(self, 'executable_ev_shadow_mode', True)
                _dec = should_veto_entry(
                    xev.theoretical_EV, xev.executable_EV,
                    shadow_mode=_shadow, is_paper=bool(getattr(self, 'paper', True)))
                _xev_dict['shadow_would_reject'] = _dec['would_reject']
                _xev_dict['veto_armed'] = _dec['veto_armed']
                option['executable_ev'] = _xev_dict
                print(f"[EXEC EV] theo={xev.theoretical_EV} "
                      f"exec={xev.executable_EV} "
                      f"spread=${xev.spread_cost} "
                      f"fill_p={xev.fill_probability} "
                      f"reasons={xev.reasons}")
                if _dec['would_reject']:
                    if not _dec['veto']:
                        _why = ("shadow" if _shadow
                                else "live account -> log-only")
                        print(f"[EXEC EV] would-reject ({_why}): executable "
                              f"EV {xev.executable_EV} <= 0 with +theoretical "
                              f"{xev.theoretical_EV}")
                    else:
                        self.last_block_reason = (
                            f"executable EV gate: post-friction EV "
                            f"({xev.executable_EV}) is non-positive despite a "
                            f"positive theoretical EV ({xev.theoretical_EV})")
                        print(f"[EXEC EV] BLOCKED (paper veto): executable EV "
                              f"{xev.executable_EV} <= 0")
                        return None
            except Exception as e:
                print(f"[EXEC EV] error (ignored): {e}")

        # ---- Entry-remediation SHADOW observers (opt-in; record-only) ---------
        # Two pure observers for the entry-side leaks the daily report exposed.
        # Both are analytics-only: they append a JSONL line and NEVER block, size
        # or alter this trade (no return, no mutation of ``option``). Flags OFF ->
        # this whole block is skipped and the entry path is byte-identical.
        if self.enable_friction_gate_shadow or self.enable_pop_recal_shadow:
            _sc = None
            _sstamp = {}
            _live_spread_pct = None
            try:
                _b = bid_price
                _a = current_option_price.get('ask')
                _mid = ((_b + _a) / 2.0) if (_b is not None and _a is not None) else None
                _live_spread_pct = (((_a - _b) / _mid) * 100.0
                                    if (_mid and _mid > 0) else None)
                _sc = {'symbol': option.get('symbol'),
                       'underlying_symbol': underlying_symbol}
                try:
                    from entry_ev_stamp import compute_entry_stamp
                    _sstamp = compute_entry_stamp(
                        option, dynamic_levels, entry_price, order_quantity,
                        bid=bid_price, ask=_a) or {}
                except Exception:
                    _sstamp = {}
            except Exception:
                _sc = None

            if self.enable_friction_gate_shadow and _sc:
                try:
                    from oracle import friction_gate_observer as _fgo
                    if self._friction_name_lookup is None:
                        self._friction_name_lookup = _fgo.load_name_friction()
                    _ev = _sstamp.get('expected_value')
                    _prem = (entry_price * 100.0 * order_quantity
                             if (entry_price and order_quantity) else None)
                    _edge_pct = (((_ev / _prem) * 100.0)
                                 if (_ev is not None and _prem) else None)
                    _fgo.observe_entry(_sc, _live_spread_pct, _edge_pct,
                                       self._friction_name_lookup)
                except Exception as e:
                    print(f"[FRICTION SHADOW] error (ignored): {e}")

            if self.enable_pop_recal_shadow and _sc:
                try:
                    from oracle import pop_recal_observer as _pro
                    if self._pop_correction_map is None:
                        self._pop_correction_map = _pro.load_correction_map()
                    _pro.observe_scoring(
                        _sc, _sstamp.get('probability_of_profit'),
                        self._pop_correction_map)
                except Exception as e:
                    print(f"[POP RECAL SHADOW] error (ignored): {e}")

        # ---- Phase 4: portfolio-level greek gate (opt-in, fail-open) ----------
        # Runs AFTER sizing so the projection uses the final contract count, and
        # BEFORE the fail-closed risk engine. Blocks an entry that would push the
        # aggregate book past a delta/vega/theta/same-direction/per-underlying
        # cap. OFF by default -> no-op (allowed) and behavior is unchanged.
        if getattr(self, 'use_portfolio_greek_limits', False):
            pf_verdict = self._portfolio_greek_check(option, order_quantity)
            if not pf_verdict.get('allowed', True):
                print(f"[PORTFOLIO] BLOCKED: {pf_verdict.get('reason')}")
                self.last_block_reason = (
                    "portfolio greek limit: " + str(pf_verdict.get('reason'))
                )
                return None

        # ---- Hard risk gate (fail-closed; last line of capital protection) ----
        # Runs AFTER budget/sentiment sizing so trade_cost is final, and BEFORE
        # the order is sent. On any breach the trade is blocked and the verdict
        # is recorded; the verdict is also attached to the placed decision below.
        risk_verdict = self._risk_check(total_cost, qty=order_quantity)
        if not risk_verdict.get('allowed', False):
            print(f"[RISK] BLOCKED: {risk_verdict.get('reason')}")
            # NOTE: SKIP-episode capture for blocked entries now happens once at
            # the scheduler (run_alpaca_intraday._enter_candidate), which records
            # the underlying + its price for the counterfactual resolver. The old
            # trader-side _record_blocked_decision is retired to avoid double rows.
            self.last_block_reason = (
                "risk engine: " + self._humanize_risk_breaches(risk_verdict)
            )
            return None
        print(f"[RISK] OK ({risk_verdict.get('reason')})")

        # Place main order
        order_data = {
            'symbol': option['symbol'],
            'qty': order_quantity,
            'side': 'buy',
            'type': 'market',
            'time_in_force': 'day',
            'asset_class': 'us_option'
        }

        paper_intent = None
        intended_qty = order_quantity
        capture = getattr(self, 'research_capture', None)
        if capture and getattr(self, 'paper', False) is True:
            try:
                from oracle.ml.attribution import make_client_order_id
                paper_intent = capture.on_paper_intent(
                    option, underlying_symbol, current_option_price, intended_qty, dynamic_levels,
                    risk_verdict, self._candidate_extra(option), getattr(self, 'trailing_arm_profit_pct', 0))
                if paper_intent:
                    order_data['client_order_id'] = make_client_order_id(paper_intent)
            except Exception as exc:
                print(f"[LEDGER] paper intent unavailable: {exc}")
            if not paper_intent:
                capture.on_scan_clock("intent_capture_failed")

        # Network/API failures must never crash the caller (fail-safe to None).
        try:
            response = requests.post(
                f"{self.base_url}/v2/orders",
                headers=self.headers,
                json=order_data,
                timeout=10,
            )
        except Exception as e:
            print(f"[ORDER ERROR] Network/API failure placing "
                  f"{option['symbol']}: {e}")
            self.last_block_reason = "a network/API error occurred submitting the order"
            return None

        if response.status_code in [200, 201]:
            try:
                order = response.json()
            except Exception as e:
                print(f"[ORDER ERROR] Order accepted (HTTP "
                      f"{response.status_code}) but response unparseable: {e}")
                self.last_block_reason = "the broker accepted the order but returned an unreadable response"
                return None
            order_id = order.get('id')

            if paper_intent:
                capture.on_order_submitted(paper_intent, order_id, qty=intended_qty,
                                           event_at=order.get('submitted_at'))
            # Confirm the fill instead of assuming the quote ask: read the REAL
            # filled_avg_price / filled_qty, and handle rejected/partial fills.
            if paper_intent:
                def record_progress(update):
                    capture.on_order_status(paper_intent, order_id, update.get('status'),
                                            update.get('updated_at'), qty=update.get('filled_qty'),
                                            price=update.get('filled_avg_price'))
                filled = self._await_fill(order_id, on_update=record_progress) or order
            else:
                filled = self._await_fill(order_id) or order
            status = filled.get('status')
            try:
                filled_qty = float(filled.get('filled_qty', 0) or 0)
            except (TypeError, ValueError):
                filled_qty = 0.0

            if paper_intent and status:
                capture.on_order_status(paper_intent, order_id, status,
                                        filled.get('canceled_at') or filled.get('updated_at'))

            if status in ('rejected', 'canceled', 'expired') and filled_qty <= 0:
                print(f"[FILL] Order {order_id} {status} with no fill; no position opened.")
                self.last_block_reason = f"the broker {status} the order with no fill"
                # Research ledger (flag-gated, fail-open): the bot ACCEPTED this
                # candidate and submitted an order, but the broker terminated it
                # with no fill. Snapshot + submitted + reject events so the
                # attempt is evidence, not silence.
                if getattr(self, 'research_capture', None):
                    try:
                        _did = paper_intent or self.research_capture.on_candidate(
                            decision_id=None, accepted=True,
                            symbol=option.get('symbol'),
                            underlying=underlying_symbol,
                            quote={'bid': bid_price,
                                   'ask': (current_option_price or {}).get('ask')},
                            direction=(option.get('type') or 'call').upper(),
                            score=option.get('score'),
                            sizing={'qty': order_quantity},
                            risk=risk_verdict,
                            dynamic_levels=dynamic_levels)
                        if not paper_intent:
                            self.research_capture.on_order_submitted(
                                _did, order_id, qty=order_quantity, event_at=(filled or {}).get('submitted_at'))
                        if not paper_intent or status == 'rejected':
                            self.research_capture.on_broker_reject(
                                _did, order_id, status=status, reason=f'broker_{status}_no_fill')
                    except Exception:
                        pass
                return None

            entry_ask = current_option_price['ask']  # quote ask drives cost model
            fill_price = None
            try:
                fap = filled.get('filled_avg_price')
                if fap:
                    fill_price = float(fap)
            except (TypeError, ValueError):
                fill_price = None

            if fill_price and fill_price > 0:
                entry_price = fill_price  # realized buy fill -> stop/take/triggers
                print(f"[FILL] {order_id} {status}: {filled_qty:g} @ ${fill_price:.2f}")
            else:
                print(f"[FILL] {order_id} {status}: no fill price yet; "
                      f"using quote ask ${entry_price:.2f}")

            if filled_qty > 0 and int(filled_qty) != order_quantity:
                print(f"[FILL] Partial/adjusted fill: {filled_qty:g} of {order_quantity}")
                order_quantity = int(filled_qty)

            # Store trade info with dynamic levels
            trade_info = {
                'order_id': order_id,
                'symbol': option['symbol'],
                'underlying_symbol': underlying_symbol,
                'entry_price': entry_price,
                'entry_bid': bid_price,
                'entry_ask': entry_ask,
                'quantity': order_quantity,
                'dynamic_stop_loss_percent': dynamic_levels['stop_loss_percent'],
                'dynamic_take_profit_percent': dynamic_levels['take_profit_percent'],
                'trailing_stop_distance': dynamic_levels['trailing_stop_distance'],
                'stop_loss_trigger': entry_price * (1 - dynamic_levels['stop_loss_percent']),
                'take_profit_trigger': entry_price * (1 + dynamic_levels['take_profit_percent']),
                'partial_close_done': False,
                'trailing_stop_active': False,
                'highest_price': entry_price,
                'entry_time': datetime.now().isoformat(),
                'market_conditions': {
                    'volatility': dynamic_levels['volatility'],
                    'momentum': dynamic_levels['momentum'],
                    'market_regime': dynamic_levels['market_regime']
                }
            }

            # Phase F (Oracle 2.1): record the UNDERLYING price at entry so a
            # thesis-decay exit can later measure adverse movement against the
            # thesis. Advisory metadata — fail-open: if the fetch fails the
            # invalidation check simply won't fire and the just-placed order is
            # untouched.
            try:
                _entry_u = self.get_current_price(underlying_symbol)
                if _entry_u is not None:
                    trade_info['entry_underlying_price'] = float(_entry_u)
            except Exception:
                pass

            # Phase 10H: freeze the entry-time belief (expected EV, POP,
            # max loss) so the calibration analytics can score this trade
            # when it closes. Analytics-only metadata — a failed stamp never
            # affects the order that was just placed.
            try:
                from entry_ev_stamp import compute_entry_stamp
                stamp = compute_entry_stamp(
                    option, dynamic_levels, entry_price, order_quantity,
                    bid=bid_price, ask=entry_ask)
                if stamp:
                    trade_info['metrics'] = stamp
                    print(f"[EV STAMP] EV ${stamp['expected_value']:+.2f} "
                          f"POP {stamp['probability_of_profit']:.0%} "
                          f"max loss ${stamp['max_loss']:.0f}")
            except Exception as e:
                print(f"[EV STAMP] skipped: {e}")

            # Upgrade C: persist the entry-time executable-EV estimate to the
            # calibration ledger, keyed by order_id, so the realized fill can be
            # scored against it at close (execution-capture ratio). Analytics
            # only — recorded, never used to alter the just-placed order. Only
            # fires when the shadow stamp was produced above; OFF -> no-op.
            if getattr(self, 'enable_executable_ev', False) \
                    and isinstance(option.get('executable_ev'), dict):
                try:
                    from oracle.execution import calibration as _calib
                    _xev = dict(option['executable_ev'])
                    _xev.update({
                        'trade_id': str(order_id),
                        'symbol': option['symbol'],
                        'qty': order_quantity,
                    })
                    _calib.record_execution_estimate(_xev)
                    print(f"[EXEC EV] estimate recorded (trade_id={order_id})")
                except Exception as e:
                    print(f"[EXEC EV] estimate record skipped: {e}")

            # Shadow-Oracle stamp: freeze an advisory Oracle opinion (regime,
            # model probabilities, agent votes/contributions) for the dashboard
            # Intelligence-Layer tiles. Recorded, never used — it cannot change
            # direction, sizing, gating, pricing or execution, and a failure
            # leaves the just-placed order untouched.
            try:
                import oracle_shadow
                shadow = oracle_shadow.compute_oracle_shadow(underlying_symbol)
                if shadow:
                    trade_info['oracle'] = shadow
                    print(f"[ORACLE SHADOW] regime {shadow.get('regime_label')} "
                          f"P(call) {shadow.get('model_p_call')}")
            except Exception as e:
                print(f"[ORACLE SHADOW] skipped: {e}")

            # Phase E (Oracle 2.1): record the frozen Oracle direction head to
            # the append-only probability ledger for later calibration. Analytics
            # only — never blocks/sizes/alters the just-placed order. Default OFF.
            if getattr(self, 'use_oracle_prob_recorder', False):
                try:
                    import oracle_prob_recorder as opr
                    _pc = (shadow or {}).get('model_p_call')
                    _pp = (shadow or {}).get('model_p_put')
                    _pnt = None
                    if _pc is not None and _pp is not None:
                        _pnt = max(0.0, 1.0 - float(_pc) - float(_pp))
                    _pid = opr.record_prediction({
                        'symbol': underlying_symbol,
                        'mode': getattr(self, 'oracle_mode', 'intraday'),
                        'trend_horizon': getattr(self, 'oracle_mode', 'intraday'),
                        'probability': {'p_call': _pc, 'p_put': _pp,
                                        'p_no_trade': _pnt},
                        'entry_underlying_price':
                            trade_info.get('entry_underlying_price'),
                    })
                    if _pid:
                        print(f"[ORACLE PROB] recorded {_pid}")
                except Exception as e:
                    print(f"[ORACLE PROB] record skipped: {e}")

            action = (option.get('type') or 'call').upper()  # CALL/PUT
            analysis_ctx = {
                'direction': action,
                'momentum': dynamic_levels.get('momentum', 0),
                'confidence': option.get('score', 0),
            }

            # Shadow recorder owns the RL loop: log the decision under ONE
            # decision_id (episode row + pending RL experience). It never blocks
            # the trade. When it is disabled, fall back to the legacy RL hook.
            if getattr(self, 'shadow_recorder', None):
                try:
                    quote = self.get_option_price(option['symbol'])
                    # Advisory evidence stamp (agent votes / regime / candlestick /
                    # feature buckets). Fail-open: a failure here leaves the just-
                    # placed order untouched and simply stores no evidence.
                    evidence = None
                    try:
                        import evidence_context
                        evidence = evidence_context.compute_evidence(
                            self._build_evidence_ctx(
                                underlying_symbol, option, dynamic_levels))
                    except Exception as e:
                        print(f"[SHADOW] evidence stamp skipped: {e}")
                    # Phase F: freeze the decay-relevant thesis fields onto the
                    # trade so the monitor can evaluate thesis-decay exits
                    # without an episodes.db lookup. Advisory only.
                    try:
                        _th = (evidence or {}).get('thesis') \
                            if isinstance(evidence, dict) else None
                        if isinstance(_th, dict):
                            trade_info['thesis'] = {
                                'direction': _th.get('direction'),
                                'mode': _th.get('mode'),
                                'invalidation_pct': _th.get('invalidation_pct'),
                                'decay_horizon_days': _th.get(
                                    'decay_horizon_days'),
                            }
                    except Exception:
                        pass
                    decision_id = self.shadow_recorder.on_decision(
                        **({"decision_id": paper_intent} if paper_intent else {}),
                        symbol=option['symbol'],
                        underlying=underlying_symbol,
                        analysis=analysis_ctx,
                        quote=quote,
                        entry_premium=entry_price,
                        qty=order_quantity,
                        mode='live-paper',
                        as_of=datetime.now().isoformat(),
                        day_of_week=datetime.now().weekday(),
                        risk=risk_verdict,
                        evidence=evidence,
                    )
                    if decision_id:
                        trade_info['decision_id'] = decision_id
                        ev_n = len(evidence) if isinstance(evidence, dict) else 0
                        print(f"[SHADOW] logged {decision_id} "
                              f"(evidence fields: {ev_n})")
                except Exception as e:
                    print(f"[SHADOW] on_decision failed: {e}")
            elif self.rl_advisor:
                try:
                    advice = self.rl_advisor.observe_and_log(
                        analysis_ctx, order['id'], action,
                        day_of_week=datetime.now().weekday()
                    )
                    print(f"[RL] Recommended: {advice['recommended_action']} | "
                          f"Rule: {advice['rule_action']} | "
                          f"Agree: {advice['agreement']}")
                except Exception as e:
                    print(f"[RL] observe failed: {e}")

            # Research ledger (flag-gated, fail-open): immutable snapshot of the
            # ACCEPTED candidate plus append-only submitted/fill lifecycle events,
            # under the SAME decision_id as episodes.db when the shadow recorder
            # minted one (otherwise the ledger mints a uuid and we attach it to
            # trade_info so the close path can find it). Never blocks the order.
            if getattr(self, 'research_capture', None):
                try:
                    _metrics = trade_info.get('metrics') or {}
                    _did = paper_intent or self.research_capture.on_candidate(
                        decision_id=trade_info.get('decision_id'),
                        accepted=True,
                        symbol=option['symbol'],
                        underlying=underlying_symbol,
                        quote={'bid': trade_info.get('entry_bid'),
                               'ask': trade_info.get('entry_ask')},
                        underlying_price=trade_info.get('entry_underlying_price'),
                        greeks={'iv': option.get('iv'),
                                'delta': option.get('delta')},
                        direction=action,
                        score=option.get('score'),
                        p_win=_metrics.get('probability_of_profit'),
                        ev=_metrics.get('expected_value'),
                        signals={'momentum': dynamic_levels.get('momentum', 0),
                                 'volatility': dynamic_levels.get('volatility')},
                        regime=dynamic_levels.get('market_regime'),
                        sizing={'qty': order_quantity},
                        risk=risk_verdict,
                        dynamic_levels=dynamic_levels,
                        extra=self._candidate_extra(option))
                    if _did and not trade_info.get('decision_id'):
                        trade_info['decision_id'] = _did
                    if not paper_intent:
                        self.research_capture.on_order_submitted(
                            _did, order_id, qty=order_quantity, limit_price=entry_price,
                            event_at=filled.get('submitted_at'))
                    if filled_qty > 0:
                        self.research_capture.on_fill(
                            _did, order_id, qty=filled_qty, price=fill_price,
                            status=status,
                            partial=(status == 'partially_filled' or filled_qty < intended_qty),
                            event_at=filled.get('filled_at'))
                except Exception:
                    pass

            # Save to active trades file (after decision_id is attached).
            self.save_active_trade(trade_info)

            return order

        # Non-2xx: surface the broker's rejection reason then fail.
        try:
            print(f"[ORDER ERROR] Order rejected for {option['symbol']} "
                  f"(HTTP {response.status_code}): {response.text[:300]}")
            self.last_block_reason = (f"the broker rejected the order "
                                      f"(HTTP {response.status_code}): {response.text[:200]}")
        except Exception:
            print(f"[ORDER ERROR] Order rejected (HTTP {response.status_code})")
            self.last_block_reason = f"the broker rejected the order (HTTP {response.status_code})"
        # Research ledger (flag-gated, fail-open): the bot ACCEPTED this
        # candidate but the broker refused the submission at the HTTP layer.
        # Snapshot + reject event so the attempt is evidence, not silence.
        if getattr(self, 'research_capture', None):
            try:
                _did = paper_intent or self.research_capture.on_candidate(
                    decision_id=None, accepted=True,
                    symbol=option.get('symbol'),
                    underlying=underlying_symbol,
                    quote={'bid': bid_price,
                           'ask': (current_option_price or {}).get('ask')},
                    direction=(option.get('type') or 'call').upper(),
                    score=option.get('score'),
                    sizing={'qty': order_quantity},
                    risk=risk_verdict,
                    dynamic_levels=dynamic_levels,
                    extra={'http_status': response.status_code})
                self.research_capture.on_broker_reject(
                    _did, status=str(response.status_code),
                    reason=(self.last_block_reason or 'broker_rejected'))
            except Exception:
                pass
        return None

    def _build_evidence_ctx(self, underlying_symbol: str, option: Dict,
                            dynamic_levels: Dict) -> Dict:
        """Assemble the market ctx for the advisory evidence stamp. Never raises.

        Reuses ``explain_context.build_explain_context`` (the same builder the
        Oracle shadow uses) for trend / momentum / realized_vol / regime /
        volume_ratio / rel_strength / candlestick, then enriches with the
        option-specific dimensions (direction / dte / delta / iv / strength).
        Every field fails open to absent so a missing slice never blocks the
        rest. This is advisory only and never affects the order just placed.
        """
        ctx: Dict = {}
        try:
            import explain_context
            # Oracle 2.1: pass the resolved strategy mode when any mode-dependent
            # feature is on so agents can self-gate and intraday enrichment can
            # resolve. mode_aware_trend (Feature 5) is the ONLY switch that
            # changes the trend numbers; the per-feature booleans gate their own
            # enrichment. All flags OFF -> mode=None -> byte-identical ctx.
            _mat = getattr(self, 'use_mode_aware_trend', False)
            _if = getattr(self, 'use_intraday_features', False)
            _ob = getattr(self, 'use_orderbook_imbalance', False)
            _lr = getattr(self, 'use_level_reclaim', False)
            _of = getattr(self, 'use_options_flow', False)
            _dg = getattr(self, 'use_dealer_gamma', False)
            _mode = (getattr(self, 'oracle_mode', 'intraday')
                     if (_mat or _if or _ob or _lr) else None)
            ctx = explain_context.build_explain_context(
                underlying_symbol, mode=_mode, mode_aware_trend=_mat,
                intraday_features=_if, orderbook_imbalance=_ob,
                level_reclaim=_lr, options_flow=_of, dealer_gamma=_dg) or {}
        except Exception:
            ctx = {}
        try:
            action = (option.get('type') or 'call').lower()
            ctx.setdefault('direction', 'up' if action == 'call' else 'down')
            # Phase E (Oracle 2.1): thread the resolved strategy mode so the
            # thesis decay horizon in the shadow slate matches the style in
            # force. Defaults to 'intraday' == the existing thesis default.
            ctx.setdefault('mode', getattr(self, 'oracle_mode', 'intraday'))
            if dynamic_levels.get('momentum') is not None:
                ctx.setdefault('momentum', dynamic_levels.get('momentum'))
            strength = option.get('score')
            if strength is None:
                strength = option.get('confidence')
            if strength is not None:
                ctx['signal_strength'] = strength
            if option.get('delta') is not None:
                ctx['delta'] = option.get('delta')
            if option.get('iv') is not None:
                ctx['iv'] = option.get('iv')
            exp = option.get('expiration')
            if exp:
                try:
                    from datetime import date
                    d = datetime.fromisoformat(str(exp)[:10]).date()
                    ctx['dte'] = max(0, (d - date.today()).days)
                except Exception:
                    pass
            # Phase E 4b (Oracle 2.1): stamp a horizon-scaled expected move so
            # the head's coherence fix can erode P(no-trade) when a big move is
            # implied. Closed-form IV*sqrt(dte/365). Only when the coherence flag
            # is on; fail-open to absent -> compute_oracle_explain no-ops (the
            # probabilities stay byte-identical to shadow behaviour).
            if getattr(self, 'use_expected_move_coherence', False):
                try:
                    iv = ctx.get('iv')
                    dte = ctx.get('dte')
                    if iv is not None and dte is not None:
                        iv = float(iv)
                        if iv > 3.0:          # looks like a percent, not decimal
                            iv /= 100.0
                        import math
                        em = iv * math.sqrt(max(int(dte), 1) / 365.0) * 100.0
                        if em > 0.0:
                            ctx['expected_move_pct'] = round(em, 4)
                except Exception:
                    pass
            # Advisory-only news enrichment for the Oracle 2.1 catalyst engine.
            # Fail-open: a news lookup failure must never disturb the ctx or the
            # order just placed. Reuses the already-initialized news_service.
            try:
                svc = getattr(self, 'news_service', None)
                if svc is not None:
                    news = svc.get_news(underlying_symbol)
                    if isinstance(news, dict):
                        if news.get('score') is not None:
                            ctx.setdefault('news_score', news.get('score'))
                        if news.get('count') is not None:
                            ctx['news_count'] = news.get('count')
            except Exception:
                pass
        except Exception:
            pass
        return ctx

    def save_active_trade(self, trade_info: Dict):
        """Save active trade for monitoring.

        Routed through json_store.append_item so the append takes the
        cross-process lock, re-reads the current on-disk list and writes
        atomically -- a concurrent monitor/reconcile write can no longer clobber
        this newly-opened trade.
        """
        json_store.append_item('active_trades.json', trade_info)

    def monitor_positions(self):
        """Monitor positions for stop loss and take profit"""
        active_file = 'active_trades.json'

        if not os.path.exists(active_file):
            return

        active_trades = json_store.read_json(active_file, [])
        if not isinstance(active_trades, list):
            return

        positions = self.get_positions()
        updated_trades = []

        for trade in active_trades:
            position = next((p for p in positions if p['symbol'] == trade['symbol']), None)

            if not position:
                # Position closed externally. Estimate realized P/L from the last
                # known option quote so the learning loop sees a real number
                # instead of the old default 0 (which silently killed the RL
                # update). Fail-open: fall back to 0 if no quote is available.
                closed_pnl = 0
                try:
                    last = self.get_option_price(trade['symbol'])
                    entry_price = trade.get('entry_price')
                    if last and entry_price:
                        exit_px = last.get('mid') or last.get('ask') or last.get('bid') or 0
                        if exit_px and entry_price:
                            closed_pnl = ((exit_px - entry_price) / entry_price) * 100
                except Exception:
                    closed_pnl = 0
                self.record_trade_outcome(trade, 'closed', closed_pnl)
                continue

            current_price = float(position['current_price']) if position['current_price'] else 0
            entry_price = trade['entry_price']

            paper_capture = getattr(self, 'research_capture', None) if getattr(self, 'paper', False) is True else None
            if paper_capture and trade.get('decision_id'):
                paper_capture.on_scan_clock("position_check" if current_price > 0 else "position_unavailable",
                                            trade['decision_id'])
            if current_price == 0:
                updated_trades.append(trade)
                continue

            pnl_percent = ((current_price - entry_price) / entry_price) * 100

            # 5-day put max-hold stop: SHADOW observer (flag-gated, fail-open).
            # Records the ACTUAL option mark once an open PUT crosses the N-day
            # boundary -- the mid-hold datum the backfill lacked -- so the
            # counterfactual becomes measured. Pure side-effect (append-only
            # JSONL): no exit, no mutation of `trade`, no `continue`. OFF or on
            # error -> the exit path below is byte-identical.
            if self.enable_put_time_stop_shadow:
                try:
                    from oracle import put_time_stop_observer as _ptss
                    _ptss.observe_position(
                        trade, pnl_percent, current_price,
                        cap_days=self.put_time_stop_days,
                        now=datetime.now())
                except Exception:
                    pass

            # Update highest price for trailing stop. Arming is gated by
            # TRAILING_ARM_PROFIT_PCT so the trade must earn protection first
            # (legacy 0 = any uptick arms).
            from exit_manager import should_arm_trailing
            if current_price > trade['highest_price']:
                trade['highest_price'] = current_price
            if not trade.get('trailing_stop_active') and should_arm_trailing(
                    entry_price, current_price, self.trailing_arm_profit_pct):
                trade['trailing_stop_active'] = True

            # Use dynamic levels or fallback to static
            stop_loss_percent = trade.get('dynamic_stop_loss_percent', 0.10) * 100
            take_profit_percent = trade.get('dynamic_take_profit_percent', 0.20) * 100
            trailing_distance = trade.get('trailing_stop_distance', 0.05)

            # Re-calculate dynamic levels for current market conditions
            underlying_symbol = trade.get('underlying_symbol', self.ticker)
            if underlying_symbol:
                current_dynamic = self.calculate_dynamic_levels(underlying_symbol)
                # Update levels if market conditions have changed significantly
                old_regime = trade.get('market_conditions', {}).get('market_regime', 'ranging')
                new_regime = current_dynamic['market_regime']

                if old_regime != new_regime:
                    print(f"[REGIME CHANGE] {old_regime} → {new_regime}")
                    stop_loss_percent = current_dynamic['stop_loss_percent'] * 100
                    take_profit_percent = current_dynamic['take_profit_percent'] * 100
                    trailing_distance = current_dynamic['trailing_stop_distance']

            # Bid-triggered stop (flag-gated, fail-open). The mark can sit above
            # the realizable bid, hiding a stop breach until the next 5-min poll
            # -> the ~-69% overshoot. When enabled, also test the stop against the
            # live bid so it fires on true exit value. Only ADDS a stop exit; a
            # missing/zero bid falls through to the existing mark-based
            # evaluate_exit below, so behavior is unchanged when off or on error.
            if getattr(self, 'use_bid_triggered_stops', False):
                try:
                    _q = self.get_option_price(trade['symbol'])
                    _bid = float((_q or {}).get('bid') or 0)
                except Exception:
                    _bid = 0
                if _bid > 0:
                    _bid_pnl = ((_bid - entry_price) / entry_price) * 100
                    if _bid_pnl <= -stop_loss_percent:
                        from exit_manager import enforce_exit
                        print(f"[STOP LOSS/BID] Bid stop at {_bid_pnl:.1f}% "
                              f"(mark {pnl_percent:.1f}%, trigger "
                              f"-{stop_loss_percent:.1f}%)")
                        enforce_exit(self, trade, position, 'dynamic_stop_loss',
                                     _bid_pnl, 'scheduler', _bid)
                        continue

            # Check for partial close at dynamic take profit level
            partial_threshold = take_profit_percent * 0.6  # 60% of take profit target
            if pnl_percent >= partial_threshold and not trade['partial_close_done']:
                self.close_partial_position(trade, position, 0.4)  # Close 40%
                trade['partial_close_done'] = True
                print(f"[PARTIAL CLOSE] Closed 40% at {pnl_percent:.1f}% (target: {partial_threshold:.1f}%)")

            else:
                # Phase 5: the stop / take-profit / trailing-stop decision is now
                # made by the shared exit manager so the Telegram monitor enforces
                # the SAME logic. Roll-on-profit, partial close, and the richer
                # should_exit_dynamically checks stay scheduler-only and keep their
                # legacy reason codes, so recorded outcomes are byte-identical.
                # check_expiration=False: the scheduler keeps expiration handling
                # inside should_exit_dynamically (reason 'dynamic_exit').
                from exit_manager import evaluate_exit, enforce_exit
                _levels = {
                    'stop_loss_percent': stop_loss_percent,
                    'take_profit_percent': take_profit_percent,
                    'trailing_stop_distance': trailing_distance,
                }
                _decision = evaluate_exit(
                    trade, current_price, _levels,
                    roll_enabled=self.roll_enabled, check_expiration=False)

                # Stop loss.
                if _decision.action == 'stop_loss':
                    print(f"[STOP LOSS] Dynamic stop at {stop_loss_percent:.1f}%")
                    enforce_exit(self, trade, position, 'dynamic_stop_loss',
                                 pnl_percent, 'scheduler', current_price)
                    continue

                # Roll-on-profit: at ROLL_TRIGGER_PCT (default MAX_TAKE_PROFIT)
                # close the winner and re-enter a cheaper, further-OTM contract on
                # the same underlying/direction. Checked before the dynamic
                # full-exit so the winner can run to the roll trigger. Only active
                # when roll_enabled.
                elif self.roll_enabled and pnl_percent >= self.roll_trigger_pct:
                    print(f"[ROLL] Trigger at {pnl_percent:.1f}% "
                          f"(>= {self.roll_trigger_pct:.1f}%)")
                    if self.roll_position(trade, position, pnl_percent):
                        self.record_trade_outcome(trade, 'roll_take_profit', pnl_percent)
                        continue
                    # No re-entry target found -> fall back to a flat take-profit.
                    _exit_oid = self.close_position(trade, position, 'roll_failed_take_profit')
                    self.record_close_with_fills(trade, 'roll_failed_take_profit',
                                                 pnl_percent, exit_order_id=_exit_oid)
                    continue

                # Dynamic take profit (full exit). When rolling is enabled the
                # exit manager suppresses this so winners run to roll_trigger_pct.
                elif _decision.action == 'take_profit':
                    print(f"[TAKE PROFIT] Dynamic target at {take_profit_percent:.1f}%")
                    enforce_exit(self, trade, position, 'dynamic_take_profit',
                                 pnl_percent, 'scheduler', current_price)
                    continue

                # Dynamic trailing stop.
                elif _decision.action == 'trailing_stop':
                    print(f"[TRAILING STOP] Dynamic trailing at {trailing_distance:.1%}")
                    enforce_exit(self, trade, position, 'dynamic_trailing_stop',
                                 pnl_percent, 'scheduler', current_price)
                    continue

            # Dynamic exit based on market conditions
            if self.should_exit_dynamically(trade, position, current_price):
                _exit_oid = self.close_position(trade, position, 'dynamic_exit')
                self.record_close_with_fills(trade, 'dynamic_exit',
                                             pnl_percent, exit_order_id=_exit_oid)
                continue

            # Phase F: thesis-decay exit (flag-gated, fail-open). Runs LAST so
            # hard stops / take-profit / trailing / dynamic exits keep priority.
            # Closes the position when its frozen entry thesis has decayed: the
            # underlying moved a full adverse sigma against it (invalidation) or
            # it was held past its decay horizon (stale). When the flag is off,
            # or the thesis snapshot / underlying price is missing, it never
            # fires -> monitoring is byte-identical.
            if getattr(self, 'use_thesis_decay_exit', False):
                try:
                    from oracle.decay import evaluate_thesis_decay
                    from exit_manager import enforce_exit
                    _th = trade.get('thesis') \
                        if isinstance(trade.get('thesis'), dict) else {}
                    _entry_dt = None
                    try:
                        _entry_dt = datetime.fromisoformat(
                            str(trade.get('entry_time')))
                    except Exception:
                        _entry_dt = None
                    _hold_days = None
                    if _entry_dt is not None:
                        _hold_days = max(
                            0.0,
                            (datetime.now() - _entry_dt).total_seconds() / 86400.0)
                    _cur_u = None
                    try:
                        _cur_u = self.get_current_price(underlying_symbol)
                    except Exception:
                        _cur_u = None
                    _decay = evaluate_thesis_decay(
                        _hold_days, _th.get('decay_horizon_days'),
                        _th.get('direction'), _th.get('invalidation_pct'),
                        trade.get('entry_underlying_price'), _cur_u,
                        horizon_grace_days=getattr(
                            self, 'thesis_decay_grace_days', 0.0))
                    if _decay.get('exit'):
                        _reason = 'thesis_' + (_decay.get('kind') or 'decay')
                        print(f"[THESIS DECAY] {_reason}: "
                              f"{_decay.get('reason')} (pnl {pnl_percent:.1f}%)")
                        enforce_exit(self, trade, position, _reason,
                                     pnl_percent, 'scheduler', current_price)
                        continue
                except Exception as e:
                    print(f"[THESIS DECAY] diagnostic error (ignored): {e}")

            updated_trades.append(trade)

        # Persist as a MERGE against the current on-disk state instead of a blind
        # overwrite. `survivors` are the rows this pass kept (with their updated
        # highest_price / trailing / partial_close / regime fields); `closed_syms`
        # are symbols from our snapshot that hit a close/exit branch. Any symbol
        # that appeared on disk during this slow loop (a concurrent append from
        # the order path) is in neither set and is therefore preserved -- this is
        # the fix for positions being silently dropped from tracking.
        survivors = {t['symbol']: t for t in updated_trades if t.get('symbol')}
        snapshot_syms = {t['symbol'] for t in active_trades if t.get('symbol')}
        closed_syms = snapshot_syms - set(survivors)
        json_store.merge_list(active_file, updates=survivors,
                              removals=closed_syms, key='symbol')

        # 5-day put stop SHADOW: resolve any newly-closed boundaries once per
        # cycle (flag-gated, fail-open). Runs after the close branches above have
        # written this pass's exits to trading_history.json, so resolve_from_history
        # can join each boundary to its realized close -> shadow_delta becomes
        # MEASURED, not assumed. Analytics-only: appends resolution lines to the
        # shadow ledger, never opens/closes/sizes/alters a trade. OFF -> skipped
        # entirely, so the live path is byte-identical.
        if self.enable_put_time_stop_shadow:
            try:
                from oracle import put_time_stop_observer as _ptss
                _ptss.resolve_from_history()
            except Exception:
                pass

    def close_partial_position(self, trade: Dict, position: Dict, percentage: float):
        """Close partial position"""
        qty_to_close = math.floor(float(position['qty']) * percentage)

        if qty_to_close > 0:
            order_data = {
                'symbol': trade['symbol'],
                'qty': qty_to_close,
                'side': 'sell',
                'type': 'market',
                'time_in_force': 'day',
                'asset_class': 'us_option'
            }

            response = requests.post(f"{self.base_url}/v2/orders", headers=self.headers, json=order_data)
            if getattr(self, 'paper', False) is True and getattr(self, 'research_capture', None):
                try:
                    self.research_capture.on_exit_order(trade.get('decision_id'), response.json().get('id'),
                                                        qty_to_close)
                except Exception:
                    pass
            print(f"[PARTIAL CLOSE] Closed {qty_to_close} contracts at +20% profit")

    def close_position(self, trade: Dict, position: Dict, reason: str):
        """Close entire position.

        Default: plain market sell (byte-identical legacy behavior). When
        USE_LIMIT_EXITS is on, place a marketable-limit sell at
        bid*(1 - LIMIT_EXIT_SLIP_PCT): since that limit is BELOW the current bid
        the order still matches the resting bid and fills at the bid in normal
        conditions, but the fill can never sweep below the limit -> the stop
        overshoot tail is capped. Fail-open: any missing bid / error falls back
        to the market order.
        """
        order_data = {
            'symbol': trade['symbol'],
            'qty': position['qty'],
            'side': 'sell',
            'type': 'market',
            'time_in_force': 'day',
            'asset_class': 'us_option'
        }

        if getattr(self, 'use_limit_exits', False):
            try:
                _q = self.get_option_price(trade['symbol'])
                _bid = float((_q or {}).get('bid') or 0)
            except Exception:
                _bid = 0
            if _bid > 0:
                _slip = max(0.0, min(getattr(self, 'limit_exit_slip_pct', 0.03), 0.5))
                _limit = round(_bid * (1.0 - _slip), 2)
                if _limit > 0:
                    order_data['type'] = 'limit'
                    order_data['limit_price'] = f"{_limit:.2f}"

        resp = requests.post(f"{self.base_url}/v2/orders", headers=self.headers, json=order_data)
        print(f"[CLOSE] Position closed ({order_data['type']}) - Reason: {reason}")
        # Fills-based close booking: surface the sell order id so the caller
        # can resolve the ACTUAL fill (record_close_with_fills). Fail-open:
        # any parse problem returns None and booking stays mark-derived.
        try:
            oid = (resp.json() or {}).get('id')
        except Exception:
            return None
        if oid and getattr(self, 'paper', False) is True and getattr(self, 'research_capture', None):
            self.research_capture.on_exit_order(trade.get('decision_id'), oid, order_data['qty'])
        return oid if isinstance(oid, str) and oid else None

    @staticmethod
    def direction_from_occ(occ_symbol: str) -> Optional[str]:
        """Infer 'call'/'put' from an OCC option symbol (…YYMMDD[C|P]NNNNNNNN).

        Active-trade rows store only the OCC ``symbol`` (no option type), so the
        roll path recovers direction from the standard layout: 8-digit strike,
        preceded by a single C/P, preceded by the 6-digit expiration. Returns
        None when the symbol doesn't match (caller then skips the roll).
        """
        if not occ_symbol or len(occ_symbol) < 9:
            return None
        cp = occ_symbol[-9].upper()
        if cp == 'C':
            return 'call'
        if cp == 'P':
            return 'put'
        return None

    @staticmethod
    def _roll_candidates(contracts, current_price, direction,
                         otm_pct, max_otm_pct):
        """Pure filter/sort for roll re-entry candidates (no network).

        Keeps same-direction contracts whose strike is between ``otm_pct`` and
        ``max_otm_pct`` out-of-the-money relative to ``current_price`` (higher
        strike for calls, lower for puts), sorted nearest-expiration first then
        nearest to the OTM floor. Quote/budget validation happens in
        ``select_roll_option``; this part is unit-testable offline.
        """
        if not current_price or current_price <= 0:
            return []
        direction = (direction or '').lower()
        out = []
        for c in contracts:
            if (c.get('type') or 'call').lower() != direction:
                continue
            try:
                strike = float(c['strike_price'])
            except (KeyError, TypeError, ValueError):
                continue
            if direction == 'call':
                low = current_price * (1 + otm_pct)
                high = current_price * (1 + max_otm_pct)
                if not (low <= strike <= high):
                    continue
                otm_dist = (strike - current_price) / current_price
            else:  # put
                low = current_price * (1 - max_otm_pct)
                high = current_price * (1 - otm_pct)
                if not (low <= strike <= high):
                    continue
                otm_dist = (current_price - strike) / current_price
            out.append((c, otm_dist))
        # Nearest expiration first, then closest to the OTM floor (least far OTM
        # that still clears the threshold) -> the cheapest reasonable re-entry.
        out.sort(key=lambda t: (t[0].get('expiration_date', '9999-99-99'), t[1]))
        return [c for c, _ in out]

    def select_roll_option(self, contracts, current_price, direction):
        """Pick a cheaper, further-OTM contract for a roll re-entry.

        Reuses the OCC quote/spread/budget validation logic but, unlike
        ``select_best_option``, deliberately targets OTM strikes (which
        ``select_best_option`` skips). Returns an option_data dict shaped for
        ``place_order_with_stops`` or None if nothing qualifies.
        """
        direction = (direction or '').lower()
        candidates = self._roll_candidates(
            contracts, current_price, direction,
            self.roll_otm_pct, self.roll_max_otm_pct,
        )
        print(f"[ROLL] {len(candidates)} OTM {direction} candidate(s) "
              f"({self.roll_otm_pct:.0%}-{self.roll_max_otm_pct:.0%} OTM)")

        for contract in candidates:
            option_symbol = contract['symbol']
            strike = float(contract['strike_price'])
            expiration = contract.get('expiration_date')

            if contract.get('mock', False):
                bid_price = contract.get('mock_bid', 0)
                ask_price = contract.get('mock_ask', 0)
            else:
                quote = self.get_option_price(option_symbol)
                if not quote or quote.get('ask', 0) <= 0:
                    continue
                ask_price = quote['ask']
                bid_price = quote['bid']
                spread_pct = ((ask_price - bid_price) / ask_price * 100) if ask_price > 0 else 100
                if spread_pct > self.max_spread_pct:
                    continue

            if ask_price <= 0:
                continue
            if ask_price * 100 > self.max_budget_per_trade:
                # Too rich for the roll; candidates are sorted cheapest-ish so a
                # later one may fit — keep scanning.
                continue

            print(f"[ROLL] Re-entry target ${strike:.2f} {direction.upper()} "
                  f"exp {expiration} ask ${ask_price:.2f}")
            return {
                'symbol': option_symbol,
                'underlying': self.ticker,
                'strike': strike,
                'expiration': expiration,
                'type': direction,
                'ask': ask_price,
                'bid': bid_price,
                'mock': contract.get('mock', False),
                'score': 0,
                'strategy_type': direction,
            }

        print("[ROLL] No OTM candidate passed quote/budget validation")
        return None

    def roll_position(self, trade: Dict, position: Dict, pnl_percent: float) -> bool:
        """Roll a winning option into a cheaper, further-OTM contract.

        Closes the current position (locking gains) only after a valid re-entry
        target is found, then opens it via ``place_order_with_stops`` so all
        gates (budget, sentiment, fail-closed risk, fill readback) still apply.
        Returns True if the old position was closed (rolled or, if re-entry
        failed after close, simply taken-profit); False if no target was found
        and the caller should flat-close instead.
        """
        underlying = trade.get('underlying_symbol', self.ticker)
        direction = self.direction_from_occ(trade.get('symbol', ''))
        if direction is None:
            print(f"[ROLL] Could not parse direction from {trade.get('symbol')}; "
                  "skipping roll")
            return False

        current_price = self.get_current_price(underlying)
        if not current_price:
            print(f"[ROLL] No underlying price for {underlying}; skipping roll")
            return False

        contracts = self.get_option_contracts(underlying)
        new_opt = self.select_roll_option(contracts, current_price, direction)
        if not new_opt:
            print("[ROLL] No suitable OTM contract; taking profit flat instead")
            return False

        # Lock gains: close the winner first, then re-enter.
        self.close_position(trade, position, 'roll_take_profit')

        qty = int(trade.get('quantity', self.quantity) or self.quantity)
        order = self.place_order_with_stops(new_opt, qty)
        if order:
            print(f"[ROLL] {trade['symbol']} -> {new_opt['symbol']} "
                  f"(+{pnl_percent:.0f}% locked, re-entered OTM)")
            self._stamp_rolled_from(new_opt['symbol'], trade)
        else:
            print("[ROLL] Re-entry order did not fill; profit already locked "
                  "by close")
        # Old position is closed either way -> handled; don't flat-close again.
        return True

    def _stamp_rolled_from(self, new_symbol: str, old_trade: Dict):
        """Tag the freshly-saved roll re-entry row for traceability.

        Adds ``rolled_from`` and carries over the originating ``source`` (e.g.
        'alpaca_scheduler') so EOD close targeting still recognizes the new row.
        Fail-open: any error is logged and ignored.
        """
        active_file = 'active_trades.json'
        try:
            if not os.path.exists(active_file):
                return
            stamped = {'done': False}

            def _mut(t):
                if (not stamped['done'] and t.get('symbol') == new_symbol
                        and 'rolled_from' not in t):
                    t['rolled_from'] = old_trade.get('symbol')
                    if old_trade.get('source') is not None:
                        t['source'] = old_trade['source']
                    stamped['done'] = True
                return t

            json_store.update_items(active_file, 'symbol', _mut)
        except Exception as e:
            print(f"[ROLL] stamp rolled_from failed (ignored): {e}")

    def should_exit_dynamically(self, trade: Dict, position: Dict, current_price: float) -> bool:
        """Determine if position should be exited based on dynamic conditions"""
        underlying_symbol = trade.get('underlying_symbol', self.ticker)

        # Time-based exit (close if near expiration)
        if 'expiration' in trade:
            days_to_expiry = (datetime.strptime(trade['expiration'], '%Y-%m-%d') - datetime.now()).days
            if days_to_expiry <= 2:
                print("[EXIT] Near expiration")
                return True

        # SIGNAL_EXITS_ENABLED=0: skip every condition-based exit below
        # (momentum reversal, vol spike, regime change, profit giveback,
        # pullback-from-high) so the position runs its stop/target race.
        # Near-expiration above still applies.
        if not getattr(self, 'signal_exits_enabled', True):
            return False

        # Get current market conditions
        current_dynamic = self.calculate_dynamic_levels(underlying_symbol)
        entry_momentum = trade.get('market_conditions', {}).get('momentum', 0)
        current_momentum = current_dynamic['momentum']

        # Momentum reversal detection (more sophisticated)
        momentum_change = abs(current_momentum - entry_momentum)
        if momentum_change > 0.08 and current_momentum * entry_momentum < 0:  # Sign reversal
            print(f"[EXIT] Momentum reversal: {entry_momentum:.2%} → {current_momentum:.2%}")
            return True

        # Volatility spike exit
        entry_volatility = trade.get('market_conditions', {}).get('volatility', 0.20)
        current_volatility = current_dynamic['volatility']
        vol_increase = (current_volatility - entry_volatility) / entry_volatility

        if vol_increase > 0.5:  # 50% volatility increase
            print(f"[EXIT] Volatility spike: {entry_volatility:.1%} → {current_volatility:.1%}")
            return True

        # Market regime change exit (if unfavorable)
        entry_regime = trade.get('market_conditions', {}).get('market_regime', 'ranging')
        current_regime = current_dynamic['market_regime']

        # Exit if regime becomes unfavorable for options
        if entry_regime in ['trending', 'ranging'] and current_regime == 'volatile':
            entry_price = trade['entry_price']
            pnl_percent = ((current_price - entry_price) / entry_price) * 100

            # Only exit if we're not in significant profit
            if pnl_percent < 15:
                print(f"[EXIT] Unfavorable regime change: {entry_regime} → {current_regime}")
                return True

        # Price action based exit
        if trade.get('highest_price'):
            entry_price = trade['entry_price']
            highest_price = trade['highest_price']

            # Calculate maximum adverse excursion (MAE) and maximum favorable excursion (MFE)
            mae = min(0, ((current_price - entry_price) / entry_price)) * 100
            mfe = ((highest_price - entry_price) / entry_price) * 100

            # Exit if we've given back too much profit after a good run
            if mfe > 20 and mae < -10:  # Had 20%+ profit but now down 10%+
                print(f"[EXIT] Profit giveback: MFE {mfe:.1f}%, current MAE {mae:.1f}%")
                return True

            # Pullback from high threshold (dynamic based on volatility)
            pullback_threshold = 0.15 + (current_volatility - 0.20) * 0.5  # Adjust for volatility
            pullback = (highest_price - current_price) / highest_price

            if pullback > pullback_threshold:
                print(f"[EXIT] Pullback {pullback:.1%} > threshold {pullback_threshold:.1%}")
                return True

        return False

    def record_close_with_fills(self, trade: Dict, outcome: str,
                                pnl_percent: float = 0, exit_order_id=None):
        """Book a bot-owned close, upgraded to broker-fill truth when possible.

        Resolves the just-placed sell via _await_fill: on a filled order the
        trade gets its REAL exit_price (filled_avg_price) and the record gets
        fills-based net dollars (outcome_states.net_dollars_from_fills,
        pnl_source='fills') — the same booking reconcile_closed_from_fills
        already does for orphan closes. Anything unresolved (no order id, not
        filled within FILL_WAIT_SEC, zero fill fields) degrades to the legacy
        mark-derived record_trade_outcome call: exit_price stays honest-None,
        never estimated. `pnl_percent` keeps its legacy mark-derived meaning
        either way.
        """
        net_dollars = None
        try:
            if isinstance(exit_order_id, str) and exit_order_id:
                order = self._await_fill(exit_order_id)
                if order and order.get('status') == 'filled':
                    px = float(order.get('filled_avg_price') or 0)
                    qty = float(order.get('filled_qty') or 0)
                    if px > 0 and qty > 0:
                        trade['exit_price'] = px
                        from outcome_states import net_dollars_from_fills
                        r = net_dollars_from_fills(
                            [{'qty': trade.get('quantity'),
                              'price': trade.get('entry_price')}],
                            [{'qty': qty, 'price': px}])
                        if r is not None:
                            net_dollars = r['net_pnl_dollars']
                            print(f"[FILL CLOSE] {trade.get('symbol')} "
                                  f"exit={px:.2f} net=${net_dollars:+.2f} (fills)")
        except Exception as e:
            print(f"[FILL CLOSE] resolve skipped ({e}); booking mark-derived")
            net_dollars = None
        return self.record_trade_outcome(
            trade, outcome, pnl_percent,
            net_pnl_dollars=net_dollars,
            pnl_source='fills' if net_dollars is not None else None,
            exit_order_id=exit_order_id)

    def record_trade_outcome(self, trade: Dict, outcome: str, pnl_percent: float = 0,
                             *, net_pnl_dollars=None, pnl_source=None,
                             exit_order_id=None):
        """Record trade outcome for learning.

        `pnl_percent` keeps its legacy mark-derived meaning (gross %). When the
        caller resolved the close from actual broker fills it passes the
        keyword-only `net_pnl_dollars` (fees-inclusive realized dollars) and
        `pnl_source` ('fills'); otherwise both default so the record is tagged
        'mark'. The legacy `pnl` field stays mark-derived — net dollars live in
        the additive `net_pnl_dollars` field so readers can tell them apart.
        """
        net_val = None
        try:
            if net_pnl_dollars is not None:
                net_val = float(net_pnl_dollars)
        except (TypeError, ValueError):
            net_val = None
        trade_record = {
            'symbol': trade['symbol'],
            'entry_time': trade['entry_time'],
            'exit_time': datetime.now().isoformat(),
            'outcome': outcome,
            'pnl_percent': pnl_percent,
            'net_pnl_dollars': net_val,
            'pnl_source': pnl_source or 'mark',
            'metrics': trade.get('metrics', {})
        }

        # Phase 10H: when the entry carried an EV stamp, flatten the frozen
        # beliefs plus the realized DOLLAR P/L onto the record so the
        # ev_calibration / pop_calibration loaders can read scheduler trades
        # directly (they key on top-level expected_value / probability_of_
        # profit / pnl). Records without a stamp keep their legacy shape.
        try:
            stamp = trade.get('metrics') or {}
            if isinstance(stamp, dict) and stamp.get('expected_value') is not None:
                pnl_dollars = None
                entry_price = trade.get('entry_price')
                qty = trade.get('quantity', 1) or 1
                if entry_price:
                    pnl_dollars = (float(entry_price) * 100.0 * float(qty)
                                   * (float(pnl_percent) / 100.0))
                trade_record.update({
                    'pnl': pnl_dollars,
                    'expected_value': stamp.get('expected_value'),
                    'probability_of_profit': stamp.get('probability_of_profit'),
                    'max_loss': stamp.get('max_loss'),
                    'ev_per_dollar_risk': stamp.get('ev_per_dollar_risk'),
                    'order_id': trade.get('order_id'),
                })
        except Exception as e:
            print(f"[EV STAMP] close flatten skipped: {e}")

        # Flatten the frozen shadow-Oracle opinion onto the top-level record so
        # the Intelligence-Layer reports (which read model_p_call / agent_votes /
        # agent_contributions / regime_label) can score this trade. Analytics
        # only — never read back into any trading decision.
        try:
            oracle = trade.get('oracle') or {}
            if isinstance(oracle, dict):
                for k in ('model_p_call', 'model_p_put', 'agent_votes',
                          'agent_contributions', 'regime_label',
                          'regime_confidence'):
                    if oracle.get(k) is not None:
                        trade_record[k] = oracle[k]
        except Exception as e:
            print(f"[ORACLE SHADOW] close flatten skipped: {e}")

        self.trading_history['trades'].append(trade_record)

        # Update ML model based on outcome
        if pnl_percent > 10:
            self.ml_model['success_patterns'].append(trade.get('metrics', {}))
        elif pnl_percent < -5:
            self.ml_model['failure_patterns'].append(trade.get('metrics', {}))

        # Adjust weights based on performance
        self.update_model_weights(pnl_percent)

        self.save_trading_history()
        self.save_ml_model()

        # Phase 4: accumulate realized dollar P/L for today's kill-switch input.
        # Side-effect only (writes realized_pnl_log.json); it never blocks a
        # trade and only feeds the switch when USE_REALIZED_PNL_KILLSWITCH is on.
        # Prefers the fills-based net when the caller supplied it; otherwise
        # Dollar P/L = entry notional * pnl_percent. Never raises.
        try:
            entry_price = trade.get('entry_price')
            qty = trade.get('quantity', 1) or 1
            realized_dollars = None
            if net_val is not None:
                realized_dollars = net_val
            elif entry_price:
                realized_dollars = float(entry_price) * 100.0 * float(qty) * (float(pnl_percent) / 100.0)
            if realized_dollars is not None:
                from realized_pnl_tracker import RealizedPnLTracker
                RealizedPnLTracker().add_realized(realized_dollars, trade.get('symbol'))
        except Exception as e:
            print(f"[REALIZED] record skipped: {e}")

        # Shadow recorder owns the close when a decision_id is present: attach
        # the NET-of-cost outcome to the same id and update the agent. No-op for
        # legacy trades without a decision_id.
        if getattr(self, 'shadow_recorder', None) and trade.get('decision_id'):
            try:
                entry_price = trade.get('entry_price')
                entry_bid = trade.get('entry_bid')
                entry_ask = trade.get('entry_ask')

                # Pull the REAL exit quote so net P/L reflects the true
                # round-trip spread instead of a price synthesized from
                # pnl_percent. Only a two-sided quote is used as bid/ask; a
                # one-sided or missing quote degrades to a mid fallback.
                exit_bid = exit_ask = exit_mid = None
                exit_quote = self.get_option_price(trade['symbol'])
                if exit_quote:
                    eb_q = exit_quote.get('bid') or 0
                    ea_q = exit_quote.get('ask') or 0
                    # Only trust a genuinely two-sided quote. A one-sided
                    # indicative quote (phantom ask, no bid) makes get_option_
                    # price return mid == that ask, which historically leaked
                    # through as a fabricated exit_price (e.g. a -53% stop
                    # recorded as +1140%). Leave exit_mid None so the gross-
                    # implied fallback below governs instead.
                    if eb_q > 0 and ea_q > 0:
                        exit_bid, exit_ask = eb_q, ea_q
                        exit_mid = exit_quote.get('mid')

                # Last-resort mid if no quote at all (keeps the loop closing).
                if exit_mid is None and entry_price:
                    exit_mid = entry_price * (1 + pnl_percent / 100.0)

                self.shadow_recorder.on_close(
                    trade['decision_id'],
                    entry_bid=entry_bid,
                    entry_ask=entry_ask,
                    exit_bid=exit_bid,
                    exit_ask=exit_ask,
                    entry_price=entry_price,
                    exit_price=exit_mid,
                    qty=trade.get('quantity', 1),
                    gross_pnl_pct=pnl_percent,
                    outcome=outcome,
                    closed_at=datetime.now().isoformat(),
                )
                print(f"[SHADOW] Outcome recorded (gross {pnl_percent:+.1f}%)")
            except Exception as e:
                print(f"[SHADOW] on_close failed: {e}")
        # Legacy RL hook (only when the shadow recorder is not handling the loop).
        elif getattr(self, 'rl_advisor', None) and pnl_percent:
            try:
                self.rl_advisor.record_outcome(trade.get('order_id'), pnl_percent)
                print(f"[RL] Outcome recorded: {pnl_percent:+.1f}%")
            except Exception as e:
                print(f"[RL] record_outcome failed: {e}")

        # Research ledger (flag-gated, fail-open): append exit + realized
        # outcome events to the decision's append-only lifecycle. Independent
        # of the shadow recorder; never affects the close that just happened.
        # pnl_percent here is GROSS; net fields are honest-None unless the
        # caller resolved them from broker fills.
        # exit_price is honest-None when unknown rather than estimated.
        if getattr(self, 'research_capture', None) and trade.get('decision_id'):
            try:
                net_pct = None
                if net_val is not None:
                    try:
                        notional = (float(trade.get('entry_price') or 0)
                                    * 100.0
                                    * float(trade.get('quantity', 1) or 1))
                        if notional > 0:
                            net_pct = net_val / notional * 100.0
                    except (TypeError, ValueError):
                        net_pct = None
                self.research_capture.on_exit(
                    trade['decision_id'],
                    order_id=exit_order_id,
                    qty=trade.get('quantity', 1) or 1,
                    exit_price=trade.get('exit_price'),
                    reason=outcome,
                    gross_pnl_pct=pnl_percent,
                    net_pnl_pct=net_pct,
                    net_pnl_dollars=net_val)
            except Exception:
                pass

        # Oracle 3.0: semantic trade memory (analytics-only, opt-in, fail-open).
        # Append a context-only postmortem so a later decision can RETRIEVE
        # lessons ("we've been burned fading this regime before"); it never
        # overrides a rule, sizes, prices, or blocks a trade. Any error -> no
        # effect (the close path is unchanged).
        if getattr(self, 'enable_semantic_trade_memory', False):
            try:
                from oracle.trade_memory import record_reflection
                stamp = trade.get('metrics') or {}
                pop = (stamp.get('probability_of_profit')
                       if isinstance(stamp, dict) else None)
                won = float(pnl_percent) > 0
                record_reflection({
                    'symbol': trade.get('symbol'),
                    'sector': trade.get('sector'),
                    'regime': (trade_record.get('regime_label')
                               or trade.get('regime')),
                    'catalyst': trade.get('catalyst'),
                    'strategy_mode': trade.get('strategy_mode'),
                    'failure_mode': None if won else outcome,
                    'expected': (f"POP {pop:.0%}"
                                 if isinstance(pop, (int, float)) else None),
                    'actual': f"{outcome} ({pnl_percent:+.1f}%)",
                    'confidence': pop,
                })
            except Exception as e:
                print(f"[TRADE MEMORY] reflection skipped: {e}")

        # Upgrade C: close the executable-EV loop. Record what execution REALLY
        # did (actual entry/exit fill, realized EV) against the entry-time
        # estimate stamped at open, keyed by the same order_id, so the fill /
        # slippage / EV models can be calibrated from real fills. Analytics
        # only — never blocks, sizes, or alters the close. OFF -> no-op.
        if getattr(self, 'enable_executable_ev', False) and trade.get('order_id'):
            try:
                from oracle.execution import calibration as _calib
                _entry = trade.get('entry_price')
                _exit = None
                _realized_ev = None
                if _entry:
                    _exit = float(_entry) * (1.0 + float(pnl_percent) / 100.0)
                    _qty = trade.get('quantity', 1) or 1
                    _realized_ev = ((_exit - float(_entry)) * 100.0
                                    * float(_qty))
                _calib.record_execution_realization(
                    str(trade['order_id']), {
                        'filled': True,
                        'actual_entry_price': _entry,
                        'actual_exit_price': _exit,
                        'realized_EV': _realized_ev,
                    })
            except Exception as e:
                print(f"[EXEC EV] realization record skipped: {e}")

    def update_model_weights(self, pnl_percent: float):
        """Update model weights based on trade performance"""
        learning_rate = 0.01

        if pnl_percent > 0:
            # Successful trade - reinforce current weights slightly
            adjustment = learning_rate * (pnl_percent / 100)
        else:
            # Failed trade - adjust weights
            adjustment = -learning_rate * (abs(pnl_percent) / 100)

        # Apply adjustments with normalization
        total = 0
        for key in self.ml_model['weights']:
            self.ml_model['weights'][key] *= (1 + adjustment)
            total += self.ml_model['weights'][key]

        # Normalize weights to sum to 1
        for key in self.ml_model['weights']:
            self.ml_model['weights'][key] /= total

    def generate_performance_report(self) -> Dict:
        """Generate performance report from trading history"""
        if not self.trading_history['trades']:
            return {'message': 'No trading history available'}

        trades = self.trading_history['trades']

        winning_trades = [t for t in trades if t['pnl_percent'] > 0]
        losing_trades = [t for t in trades if t['pnl_percent'] < 0]

        total_pnl = sum(t['pnl_percent'] for t in trades)
        avg_win = sum(t['pnl_percent'] for t in winning_trades) / len(winning_trades) if winning_trades else 0
        avg_loss = sum(t['pnl_percent'] for t in losing_trades) / len(losing_trades) if losing_trades else 0

        return {
            'total_trades': len(trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'win_rate': len(winning_trades) / len(trades) * 100 if trades else 0,
            'avg_win_percent': avg_win,
            'avg_loss_percent': avg_loss,
            'total_pnl_percent': total_pnl,
            'current_weights': self.ml_model['weights'],
            'patterns_learned': {
                'success': len(self.ml_model['success_patterns']),
                'failure': len(self.ml_model['failure_patterns'])
            }
        }

    def trade_symbol(self, ticker: str = None, quantity: int = None):
        """Trade specified symbol with quantity"""
        symbol = ticker or self.ticker
        qty = quantity or self.quantity

        if not symbol:
            print("[ERROR] No ticker symbol specified")
            return False

        print(f"[TRADE] Looking for {symbol} options with quantity {qty}")

        # Check options access first
        has_options_access = self.check_options_access()
        if not has_options_access:
            print(f"[WARNING] Alpaca account lacks options trading access")
            print(f"[INFO] Using simulation mode with real market analysis")

        # Get current price
        current_price = self.get_current_price(symbol)
        if not current_price:
            print(f"[ERROR] Cannot get current price for {symbol}")
            return False

        print(f"[PRICE] {symbol} current price: ${current_price:.2f}")

        # Get option chain and select best option
        contracts = self.get_option_contracts(symbol)
        if not contracts:
            print(f"[ERROR] No option contracts found for {symbol}")
            return False

        best_option = self.select_best_option(contracts, current_price)
        if not best_option:
            print(f"[ERROR] No suitable options found for {symbol}")
            return False

        print(f"[SELECTED] {best_option['symbol']} - Score: {best_option.get('score', 0):.2f}")

        # Check if this is a mock contract
        if best_option.get('mock', False):
            print(f"[SIMULATION] Mock option selected - no real order will be placed")
            print(f"[SIMULATION] To enable real options trading, upgrade to Alpaca Pro")
            return True  # Return success for simulation

        # Place real order
        order = self.place_order_with_stops(best_option, qty)
        if order:
            print(f"[SUCCESS] Real order placed for {qty} contracts of {symbol}")
            return True
        else:
            print(f"[ERROR] Failed to place order for {symbol}")
            return False

    def check_options_access(self) -> bool:
        """Check if account has options trading access"""
        try:
            response = requests.get(
                f"{self.base_url}/v2/options/contracts",
                headers=self.headers,
                params={'underlying_symbols': 'AAPL', 'limit': 1}
            )
            return response.status_code == 200
        except:
            return False

    def get_option_contracts(self, ticker: str):
        """Get option contracts for ticker including both calls and puts"""
        # First check if options are available
        if not self.check_options_access():
            print(f"[OPTIONS] Alpaca account does not have options access")
            print(f"[OPTIONS] Generating mock option contracts for {ticker}")
            return self.generate_mock_option_contracts(ticker)

        # Fetch window is driven by the DTE knobs (OPTION_MIN_DTE / OPTION_MAX_DTE,
        # defaults 30/90) so the chain we pull and the DTE-targeting gate share one
        # source of truth. Set them in .env to trade shorter/longer expirations.
        expiration_start = (datetime.now() + timedelta(days=self.option_min_dte)).strftime('%Y-%m-%d')
        expiration_end = (datetime.now() + timedelta(days=self.option_max_dte)).strftime('%Y-%m-%d')

        # Bound strikes to a window around the current price. Without this the
        # endpoint returns the lowest strikes first (deep ITM), so for a
        # high-priced underlying the whole page is far-ITM contracts whose
        # premium blows the per-trade budget -> nothing qualifies. A +/-20%
        # window keeps the near-the-money (affordable) strikes for any price.
        price = self.get_current_price(ticker)
        strike_params = {}
        if price:
            strike_params['strike_price_gte'] = round(price * 0.80, 2)
            strike_params['strike_price_lte'] = round(price * 1.20, 2)

        # Get both calls and puts
        all_contracts = []

        for option_type in ['call', 'put']:
            response = requests.get(
                f"{self.base_url}/v2/options/contracts",
                headers=self.headers,
                params={
                    'underlying_symbols': ticker,
                    'expiration_date_gte': expiration_start,
                    'expiration_date_lte': expiration_end,
                    'type': option_type,
                    'limit': 100,
                    **strike_params
                }
            )

            if response.status_code == 200:
                contracts = response.json().get('option_contracts', [])
                # Add type to each contract
                for contract in contracts:
                    contract['type'] = option_type
                all_contracts.extend(contracts)

        if not all_contracts:
            print(f"[OPTIONS] No real contracts found, using mock contracts for {ticker}")
            return self.generate_mock_option_contracts(ticker)

        return all_contracts

    # ----------------------------------------------------------------------- #
    # Phase 6A: defined-risk spread PROPOSALS (simulation only, never trades)
    # ----------------------------------------------------------------------- #
    def _spread_leg_from_contract(self, contract: Dict, action: str):
        """Build a spread_builder.SpreadLeg from a chain contract + a live quote.

        Pulls bid/ask from the options-quotes endpoint; a missing/zero quote is
        passed through as None so the builder's `missing_quote` gate fires. OI /
        volume are taken from the contract when present (else None -> liquidity
        gate fails open). No orders, ever.
        """
        from spread_builder import SpreadLeg

        def _f(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        sym = contract.get('symbol', '')
        quote = self.get_option_price(sym) or {}
        bid = quote.get('bid')
        ask = quote.get('ask')
        return SpreadLeg(
            action=action, option_type=contract.get('type', ''),
            strike=_f(contract.get('strike_price')) or 0.0,
            bid=bid if (bid and bid > 0) else None,
            ask=ask if (ask and ask > 0) else None,
            symbol=sym, expiration=contract.get('expiration_date', ''),
            open_interest=_f(contract.get('open_interest')),
            volume=_f(contract.get('volume')),
        )

    def propose_spread(self, ticker: str = None, config=None):
        """Build the best defined-risk spread PROPOSAL for ``ticker`` (no orders).

        Fully fail-open: any error/empty data -> a `no_trade` proposal whose
        reason names the cause. Steps:
          1. price + IV/HV -> volatility state; momentum -> trend.
          2. select_spread_strategy(vol_state, trend) -> strategy (or no_trade).
          3. snap target strikes to the nearest available, fetch per-leg quotes.
          4. spread_builder.build_spread applies all hard safety rejections.
          5. log the [SPREAD_PROPOSAL] block and return the proposal object.

        This method NEVER submits an order; it only returns a proposal object.
        """
        from spread_builder import (
            SpreadConfig, build_spread, classify_volatility, classify_trend,
            select_spread_strategy, format_proposal_log, no_trade_proposal,
            compute_oracle_score, quality_check, map_reason_to_quality,
            BULLISH_PUT_CREDIT_SPREAD, BEARISH_CALL_CREDIT_SPREAD,
            DEBIT_CALL_SPREAD, DEBIT_PUT_SPREAD, IRON_CONDOR, NO_TRADE,
            REASON_MISSING_CHAIN, REASON_WEAK_VOL_EDGE,
        )

        symbol = (ticker or self.ticker or '').upper()
        cfg = config or SpreadConfig.from_env()

        try:
            if not symbol:
                return no_trade_proposal("no_symbol", symbol)

            price = self.get_current_price(symbol)
            if not price or price <= 0:
                return no_trade_proposal("no_underlying_price", symbol)

            # 1) Signals: IV/HV -> vol state, momentum -> trend.
            hv = self.calculate_volatility(symbol)
            momentum = self.calculate_momentum(symbol)
            trend = classify_trend(momentum, cfg)

            contracts = self.get_option_contracts(symbol) or []
            if not contracts:
                return no_trade_proposal(REASON_MISSING_CHAIN, symbol)

            # Use the nearest available expiration as the structure's expiry.
            expirations = sorted({c.get('expiration_date') for c in contracts
                                  if c.get('expiration_date')})
            if not expirations:
                return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
            target_exp = expirations[0]
            chain = [c for c in contracts if c.get('expiration_date') == target_exp]

            calls = {}
            puts = {}
            for c in chain:
                try:
                    k = float(c.get('strike_price'))
                except (TypeError, ValueError):
                    continue
                (calls if c.get('type') == 'call' else puts)[k] = c
            call_strikes = sorted(calls)
            put_strikes = sorted(puts)

            # IV from an ATM call snapshot (fail-open: None -> vol_state unknown).
            iv = None
            if call_strikes:
                atm = min(call_strikes, key=lambda s: abs(s - price))
                iv = (self.get_option_snapshot(calls[atm].get('symbol', '')) or {}).get('iv')
            vol_state = classify_volatility(iv, hv, cfg)

            # 2) Strategy selection (Requirement 4).
            strategy = select_spread_strategy(vol_state, trend)
            print(f"[SPREAD] {symbol} price={price:.2f} iv={iv} hv={hv:.3f} "
                  f"vol_state={vol_state} momentum={momentum:.4f} trend={trend} "
                  f"-> strategy={strategy}")
            if strategy == NO_TRADE:
                return no_trade_proposal(
                    f"{REASON_WEAK_VOL_EDGE} vol={vol_state} trend={trend}", symbol)

            # 3) Snap target strikes to nearest available, then build legs.
            def near(strikes, target):
                return min(strikes, key=lambda s: abs(s - target))

            W = cfg.wing_width
            legs = []
            if strategy == BULLISH_PUT_CREDIT_SPREAD:
                if len(put_strikes) < 2:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                short_k = near(put_strikes, price * 0.98)
                long_k = near(put_strikes, short_k - W)
                if long_k >= short_k:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                legs = [self._spread_leg_from_contract(puts[short_k], 'sell'),
                        self._spread_leg_from_contract(puts[long_k], 'buy')]
            elif strategy == BEARISH_CALL_CREDIT_SPREAD:
                if len(call_strikes) < 2:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                short_k = near(call_strikes, price * 1.02)
                long_k = near(call_strikes, short_k + W)
                if long_k <= short_k:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                legs = [self._spread_leg_from_contract(calls[short_k], 'sell'),
                        self._spread_leg_from_contract(calls[long_k], 'buy')]
            elif strategy == DEBIT_CALL_SPREAD:
                if len(call_strikes) < 2:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                long_k = near(call_strikes, price)
                short_k = near(call_strikes, long_k + W)
                if short_k <= long_k:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                legs = [self._spread_leg_from_contract(calls[long_k], 'buy'),
                        self._spread_leg_from_contract(calls[short_k], 'sell')]
            elif strategy == DEBIT_PUT_SPREAD:
                if len(put_strikes) < 2:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                long_k = near(put_strikes, price)
                short_k = near(put_strikes, long_k - W)
                if short_k >= long_k:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                legs = [self._spread_leg_from_contract(puts[long_k], 'buy'),
                        self._spread_leg_from_contract(puts[short_k], 'sell')]
            elif strategy == IRON_CONDOR:
                if len(put_strikes) < 2 or len(call_strikes) < 2:
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                short_put_k = near(put_strikes, price * 0.97)
                long_put_k = near(put_strikes, short_put_k - W)
                short_call_k = near(call_strikes, price * 1.03)
                long_call_k = near(call_strikes, short_call_k + W)
                if not (long_put_k < short_put_k < short_call_k < long_call_k):
                    return no_trade_proposal(REASON_MISSING_CHAIN, symbol)
                legs = [self._spread_leg_from_contract(puts[long_put_k], 'buy'),
                        self._spread_leg_from_contract(puts[short_put_k], 'sell'),
                        self._spread_leg_from_contract(calls[short_call_k], 'sell'),
                        self._spread_leg_from_contract(calls[long_call_k], 'buy')]
            else:
                return no_trade_proposal("unknown_strategy", symbol)

            # 4) Build + validate (all hard safety gates live in the builder).
            proposal = build_spread(strategy, legs, cfg, symbol)

            if proposal.is_tradeable:
                # Recompute the oracle_score with the MEASURED vol_state/trend
                # (the builder's default score assumes only selection-alignment).
                proposal.oracle_score = compute_oracle_score(
                    proposal, cfg, vol_state=vol_state, trend=trend)
                # Phase 6B quality floors (no-ops unless configured).
                q = quality_check(proposal, cfg)
                if q:
                    proposal = no_trade_proposal(q, symbol, proposal.legs)
            else:
                # Surface a Phase-6B quality reason for the hard-safety rejection.
                proposal.reason = map_reason_to_quality(proposal.reason)

            # 5) Log the required [SPREAD_PROPOSAL] block.
            print(format_proposal_log(proposal))
            return proposal
        except Exception as e:
            print(f"[SPREAD] propose_spread error (ignored): {e}")
            return no_trade_proposal(f"error:{type(e).__name__}", symbol)

    def calculate_black_scholes_price(self, S: float, K: float, T: float, r: float, sigma: float, option_type: str = 'call') -> float:
        """Calculate option price using Black-Scholes model"""
        from math import log, sqrt, exp
        from scipy.stats import norm

        # Black-Scholes formula
        d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
        d2 = d1 - sigma * sqrt(T)

        if option_type.lower() == 'call':
            price = S * norm.cdf(d1) - K * exp(-r * T) * norm.cdf(d2)
        else:  # put
            price = K * exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

        return max(price, 0.01)  # Minimum price of $0.01

    def generate_mock_option_contracts(self, ticker: str):
        """Generate realistic mock option contracts with Black-Scholes pricing"""
        current_price = self.get_current_price(ticker)
        if not current_price:
            return []

        # Calculate volatility for more accurate pricing
        volatility = self.calculate_volatility(ticker)

        # Risk-free rate (approximate current rate)
        risk_free_rate = 0.045  # 4.5% annual rate

        # Generate realistic strikes around current price
        contracts = []
        base_date = datetime.now() + timedelta(days=45)  # ~6 weeks out
        exp_date = base_date.strftime('%Y-%m-%d')
        days_to_exp = 45
        time_to_exp = days_to_exp / 365.0  # Convert to years

        # Generate ITM and OTM strikes
        strikes = [
            current_price * 0.95,  # 5% ITM call
            current_price * 0.97,  # 3% ITM call
            current_price * 1.03,  # 3% OTM call
            current_price * 1.05,  # 5% OTM call
        ]

        for i, strike in enumerate(strikes):
            strike_rounded = round(strike, 2)

            # Calculate realistic prices using Black-Scholes
            call_price = self.calculate_black_scholes_price(
                current_price, strike_rounded, time_to_exp, risk_free_rate, volatility, 'call'
            )
            put_price = self.calculate_black_scholes_price(
                current_price, strike_rounded, time_to_exp, risk_free_rate, volatility, 'put'
            )

            contracts.extend([
                {
                    'symbol': f'{ticker}{base_date.strftime("%y%m%d")}C{int(strike_rounded * 1000):08d}',
                    'strike_price': str(strike_rounded),
                    'expiration_date': exp_date,
                    'type': 'call',
                    'mock': True,
                    'mock_bid': call_price * 0.98,  # Slightly below mid
                    'mock_ask': call_price * 1.02   # Slightly above mid
                },
                {
                    'symbol': f'{ticker}{base_date.strftime("%y%m%d")}P{int(strike_rounded * 1000):08d}',
                    'strike_price': str(strike_rounded),
                    'expiration_date': exp_date,
                    'type': 'put',
                    'mock': True,
                    'mock_bid': put_price * 0.98,
                    'mock_ask': put_price * 1.02
                }
            ])

        return contracts


def main():
    """Command line interface for options trading"""
    parser = argparse.ArgumentParser(description='Smart Options Trader - Trade any symbol with specified quantity')
    parser.add_argument('command', help='Command: SYMBOL QUANTITY (e.g., "IREN 5", "AAPL 3")')
    parser.add_argument('--monitor', action='store_true', help='Monitor existing positions')
    parser.add_argument('--status', action='store_true', help='Show performance status')
    parser.add_argument('--continuous', action='store_true', help='Run continuous monitoring')

    args = parser.parse_args()

    # Parse command for symbol and quantity
    parts = args.command.upper().split()

    if len(parts) == 2:
        symbol, quantity_str = parts
        try:
            quantity = int(quantity_str)
        except ValueError:
            print(f"[ERROR] Invalid quantity: {quantity_str}")
            return 1
    else:
        print(f"[ERROR] Invalid command format. Use: SYMBOL QUANTITY (e.g., 'IREN 5')")
        return 1

    # Initialize trader
    trader = SmartOptionsTrader(ticker=symbol, quantity=quantity)

    # Reconcile any open positions / pending trades left over from a prior run
    # before doing anything else (trade, monitor, or status).
    trader.reconcile_open_trades()

    if args.status:
        report = trader.generate_performance_report()
        print("\n=== PERFORMANCE REPORT ===")
        for key, value in report.items():
            print(f"{key}: {value}")
        return 0

    if args.monitor:
        print(f"[MONITOR] Checking existing positions...")
        trader.monitor_positions()
        return 0

    if args.continuous:
        print(f"[CONTINUOUS] Starting continuous trading for {symbol} with quantity {quantity}")
        import time
        while True:
            try:
                trader.monitor_positions()
                time.sleep(60)  # Check every minute
            except KeyboardInterrupt:
                print("\n[STOP] Continuous monitoring stopped")
                break
        return 0

    # Execute single trade
    print(f"[START] Smart Options Trader")
    print(f"[TARGET] {symbol} with quantity {quantity}")

    success = trader.trade_symbol()

    if success:
        print(f"[COMPLETE] Trade executed successfully")
        return 0
    else:
        print(f"[FAILED] Trade execution failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
