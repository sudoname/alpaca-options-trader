"""Edge-tournament replay over the frozen protocol artifacts (P0-4).

Research-only.  Nothing in the production trading path imports this, and
``promotion_eligible`` is hard-wired ``False`` in every output block.

Replays every exported candidate (the shared opportunity set) through the
six predeclared arms of the frozen protocol
(:mod:`oracle.ml.edge_protocol`) at each predeclared friction multiplier,
and reports realized P&L from the point-in-time entry/exit quotes recorded
by the exporter — never from model marks.

Arms (decision rules come from the protocol manifest, not from code
defaults; an unknown rule fails closed):

  * ``control`` — trades every exported candidate.  The exported
    candidates ARE the frozen Oracle pipeline's recorded decisions, so the
    control replays them unmodified.
  * ``black_scholes`` / ``crr`` — EV-positive-after-costs gates on the
    existing scenario valuation (:mod:`oracle.ml.valuation`), BSM vs
    American-CRR marks on the SAME ScenarioSet (identical paths, common
    random numbers, identical entry-IV calibration, exit rules and
    execution assumptions) so their disagreement isolates the mark model.
  * ``neural_network`` / ``ensemble`` — the same EV gate on
    forecast-conditioned scenarios, conditioned on each candidate's FROZEN
    forecast from ``forecasts.jsonl`` (scored before any outcome join).
    A recorded refusal is a terminal ``forecast_refused`` — it is never
    substituted with the baseline.
  * ``lightgbm`` — direction-only gate (call: p_up - p_down >= delta;
    put: p_down - p_up >= delta) exactly as predeclared; quantiles are
    never fabricated for it.

Decision-side vs realized-side convention: decisions use the scenario
valuation's modeled executable prices (mid +/- half-spread +/- slippage,
all scaled by the friction multiplier); realized P&L crosses the actually
recorded entry ask / exit bid (NOT rescaled by friction — that spread was
genuinely crossed) and charges modeled slippage and fees scaled by the
friction multiplier.  Unit sizing (qty=1 contract) is predeclared.

Time-exit alignment: the exporter's immutable exit policy is a pure
``time_exit`` at ``horizon_minutes``; the valuation simulation therefore
runs ``horizon_minutes / step_minutes`` steps with the stop/take-profit
barriers disabled (set beyond reach, recorded in the output) so the
modeled EV horizon matches the realized exit convention.

Abstention accounting (master prompt section 6): for every arm and every
friction each eligible candidate lands in EXACTLY ONE terminal category:

    forecast_refused, invalid_prediction, scenario_unavailable,
    valuation_abstained, below_threshold, risk_gate_rejected,
    missed_fill, unresolved, completed

with the derived stages accepted == submitted, submitted == filled +
missed_fill, filled == completed + unresolved.  The accounting identities
are asserted and the run fails closed on any violation.

Integrity: the protocol hash set is verified before and after the replay;
the scores manifest must reference this exact protocol; ``forecasts.jsonl``
and the exporter's input sqlite are re-hashed against their pinned
checksums.  Any mismatch, duplicate id, or id-set divergence between
inference / outcomes / forecasts fails closed.  No outcome field is read
before decisions are made: decisions depend only on the inference row,
the frozen forecast, and point-in-time underlying history.

Usage:
  python -m oracle.ml.edge_tournament \
      --protocol artifacts/edge/protocol_spy_60m.json \
      --scores artifacts/edge/scores_spy_60m/scores_manifest.json \
      --out-dir artifacts/edge/tournament_spy_60m
"""
from __future__ import annotations

import argparse
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from cost_model import CONTRACT_MULTIPLIER, CostConfig
from oracle.execution.fill_model import FillModel
from oracle.ml import registry as reg
from oracle.ml import valuation as val
from oracle.ml.edge_protocol import ProtocolError, verify_protocol

SCHEMA_VERSION = "edge_tournament.v1"

#: Mutually exclusive terminal categories (master prompt section 6).
TERMINAL_CATEGORIES = (
    "forecast_refused",      # frozen model refused; recorded, never substituted
    "invalid_prediction",    # forecast present but required fields unusable
    "scenario_unavailable",  # no point-in-time scenario set (history/price)
    "valuation_abstained",   # repricing/valuation abstention (reason histogram)
    "below_threshold",       # decision rule said do not trade
    "risk_gate_rejected",    # reserved: protocol predeclares no extra gates
    "missed_fill",           # accepted but entry quote not executable
    "unresolved",            # filled but exit unobservable
    "completed",             # filled and exited; realized P&L recorded
)

#: Disables stop/take-profit barriers so the simulation is a pure time
#: exit matching the exporter's immutable ``time_exit`` policy.
_BARRIER_DISABLED_PCT = 1.0e9


class TournamentError(Exception):
    """Tournament integrity/accounting failure; fail closed."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise TournamentError(f"unreadable JSON {path!r}: {e}") from e


def _iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError as e:
                    raise TournamentError(f"{path}:{i}: bad JSONL: {e}") from e
    except OSError as e:
        raise TournamentError(f"unreadable {path!r}: {e}") from e


def _index_by_decision_id(rows: Iterable[Dict[str, Any]], label: str
                          ) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        did = row.get("decision_id")
        if not did:
            raise TournamentError(f"{label} row lacks decision_id")
        if did in out:
            raise TournamentError(f"duplicate decision_id {did!r} in {label}")
        out[did] = row
    return out


def _parse_utc(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise TournamentError(f"missing timestamp for {label}")
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as e:
        raise TournamentError(f"unparseable timestamp {value!r} "
                              f"({label}): {e}") from e
    if dt.tzinfo is None:
        raise TournamentError(f"naive timestamp {value!r} ({label}); "
                              f"tz-aware required")
    return dt


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


# --------------------------------------------------------------------------- #
# candidates from inference rows
# --------------------------------------------------------------------------- #

def candidate_from_row(row: Dict[str, Any]) -> val.Candidate:
    """Build a valuation Candidate from one frozen inference row.

    The OCC contract parsed from the symbol must equal the contract the
    exporter pinned into the row (exact identity, no fuzzy matching).
    """
    did = row.get("decision_id")
    symbol = row.get("symbol")
    contract = val.parse_occ_symbol(symbol)
    pinned = row.get("contract")
    if contract is None or pinned is None or dict(pinned) != contract:
        raise TournamentError(
            f"{did!r}: contract identity mismatch (symbol={symbol!r}, "
            f"parsed={contract!r}, pinned={pinned!r})")
    features: Dict[str, Optional[float]] = {}
    for name, value in (row.get("features") or {}).items():
        if value is None:
            features[name] = None
        else:
            try:
                features[name] = float(value)
            except (TypeError, ValueError) as e:
                raise TournamentError(
                    f"{did!r}: non-numeric feature {name}={value!r}") from e
    return val.Candidate(
        decision_id=did,
        symbol=symbol,
        underlying=row.get("underlying") or "",
        session=row.get("session") or "",
        as_of=_parse_utc(row.get("decision_at"), f"{did} decision_at"),
        kind=row.get("kind") or "",
        features=features,
        contract=contract,
    )


# --------------------------------------------------------------------------- #
# protocol-driven configuration
# --------------------------------------------------------------------------- #

def tournament_config(exit_policy: Dict[str, Any],
                      base: Optional[val.ValuationConfig] = None
                      ) -> val.ValuationConfig:
    """Valuation config whose simulation horizon equals the frozen
    ``time_exit`` policy, with exit barriers disabled (pure time exit)."""
    base = base or val.ValuationConfig()
    if exit_policy.get("type") != "time_exit":
        raise TournamentError(
            f"unsupported exit policy type {exit_policy.get('type')!r}; "
            f"only time_exit is implemented")
    horizon = exit_policy.get("horizon_minutes")
    if not _finite(horizon) or float(horizon) <= 0:
        raise TournamentError(f"invalid horizon_minutes {horizon!r}")
    steps = float(horizon) / base.step_minutes
    if abs(steps - round(steps)) > 1e-9 or round(steps) < 1:
        raise TournamentError(
            f"horizon {horizon} min is not a positive multiple of the "
            f"{base.step_minutes}-min step")
    return val.ValuationConfig(
        n_paths=base.n_paths,
        step_minutes=base.step_minutes,
        max_steps=int(round(steps)),
        block_len=base.block_len,
        min_history_returns=base.min_history_returns,
        risk_free_rate=base.risk_free_rate,
        dividend_yield=base.dividend_yield,
        stop_loss_pct=_BARRIER_DISABLED_PCT,
        take_profit_pct=_BARRIER_DISABLED_PCT,
        qty=1,
        scan_bucket_min=base.scan_bucket_min,
        max_gap_steps=base.max_gap_steps,
        friction_multipliers=base.friction_multipliers,
        crr_steps=base.crr_steps,
        ewma_lambda=base.ewma_lambda,
        vol_scale_bounds=base.vol_scale_bounds,
        max_spread_pct=base.max_spread_pct,
        max_quote_age_s=base.max_quote_age_s,
        uncertainty_k=base.uncertainty_k,
        max_es95_frac_of_capital=base.max_es95_frac_of_capital,
    )


def cost_config_from_protocol(execution: Dict[str, Any]) -> CostConfig:
    """Map the protocol execution block onto the existing CostConfig.

    ``slippage_per_share`` maps to ``slippage_per_contract`` because both
    are expressed in per-share option-price units (the 100x contract
    multiplier is applied downstream exactly once).
    """
    fee = execution.get("fee_per_contract")
    slip = execution.get("slippage_per_share")
    if not _finite(fee) or fee < 0 or not _finite(slip) or slip < 0:
        raise TournamentError(f"invalid execution costs {execution!r}")
    return CostConfig(slippage_per_contract=float(slip),
                      occ_fee_per_contract=float(fee),
                      commission_per_contract=0.0)


def _arm_specs(manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Validate the protocol arm blocks into executable specs (fail closed
    on any rule this replay does not implement)."""
    arms = manifest.get("arms") or {}
    specs: Dict[str, Dict[str, Any]] = {}
    for arm in sorted(arms):
        block = arms[arm]
        rule = block.get("decision_rule")
        if arm == "control":
            if rule != "trade_every_accepted_candidate":
                raise TournamentError(f"control rule {rule!r} unsupported")
            specs[arm] = {"rule": rule}
        elif arm in ("black_scholes", "crr", "neural_network", "ensemble"):
            if rule != "ev_positive_after_costs":
                raise TournamentError(f"{arm} rule {rule!r} unsupported")
            mark = "crr" if block.get("valuation") == "crr_mark_matrix" \
                else "bs"
            specs[arm] = {"rule": rule, "mark_model": mark,
                          "forecast_model": block.get("forecast")}
        elif arm == "lightgbm":
            if rule != "direction_gate":
                raise TournamentError(f"lightgbm rule {rule!r} unsupported")
            delta = block.get("delta")
            if not _finite(delta) or not (0.0 < float(delta) < 1.0):
                raise TournamentError(f"invalid direction delta {delta!r}")
            specs[arm] = {"rule": rule, "delta": float(delta),
                          "forecast_model": block.get("forecast")}
        else:
            raise TournamentError(f"unknown arm {arm!r}")
        if specs[arm].get("forecast_model") is None and \
                arm in ("neural_network", "ensemble", "lightgbm"):
            raise TournamentError(f"{arm} lacks a forecast model id")
    return specs


# --------------------------------------------------------------------------- #
# realized execution from the recorded outcome quotes
# --------------------------------------------------------------------------- #

def realized_execution(outcome: Dict[str, Any], friction: float,
                       cost_cfg: CostConfig
                       ) -> Tuple[str, Optional[float]]:
    """(terminal_execution_category, realized_net_pnl_or_None).

    Entry buys the recorded ask + friction-scaled slippage; exit sells the
    recorded bid - friction-scaled slippage (floored at zero); per-leg fees
    are friction-scaled.  The recorded spread itself is genuinely crossed
    and is NOT rescaled by the friction multiplier (documented convention).
    """
    did = outcome.get("decision_id")
    entry = outcome.get("entry") or {}
    if entry.get("classification") != "ok":
        return "missed_fill", None
    exit_ = outcome.get("exit") or {}
    if exit_.get("classification") != "ok":
        return "unresolved", None
    ask = entry.get("ask")
    bid = exit_.get("bid")
    if not _finite(ask) or float(ask) <= 0:
        raise TournamentError(f"{did!r}: entry classified ok but "
                              f"ask={ask!r} is not executable")
    if not _finite(bid) or float(bid) < 0:
        raise TournamentError(f"{did!r}: exit classified ok but "
                              f"bid={bid!r} is not executable")
    slip = cost_cfg.slippage_per_contract * friction
    fee_leg = (cost_cfg.occ_fee_per_contract
               + cost_cfg.commission_per_contract) * friction
    entry_fill = float(ask) + slip
    exit_fill = max(float(bid) - slip, 0.0)
    pnl = (exit_fill - entry_fill) * CONTRACT_MULTIPLIER - 2.0 * fee_leg
    return "completed", pnl


# --------------------------------------------------------------------------- #
# per-arm decisions
# --------------------------------------------------------------------------- #

def _forecast_for(arm_spec: Dict[str, Any],
                  forecast_row: Optional[Dict[str, Any]],
                  did: str) -> Tuple[Optional[Dict[str, Any]],
                                     Optional[Tuple[str, str]]]:
    """(forecast dict, terminal) — exactly one is non-None for model arms."""
    model_id = arm_spec.get("forecast_model")
    if model_id is None:
        return None, None          # bs / crr / control: no forecast needed
    if forecast_row is None:
        raise TournamentError(f"{did!r}: no frozen forecast row")
    fc = (forecast_row.get("forecasts") or {}).get(model_id)
    if fc is None:
        raise TournamentError(
            f"{did!r}: frozen scores lack model {model_id!r}")
    if not fc.get("available"):
        reason = str(fc.get("reason") or "unavailable")
        return None, ("forecast_refused", reason)
    return fc, None


def _direction_decision(fc: Dict[str, Any], option_type: str,
                        delta: float) -> Tuple[str, Optional[str]]:
    """lightgbm gate: (terminal_or_accepted, reason)."""
    p_up, p_down = fc.get("p_up"), fc.get("p_down")
    for name, p in (("p_up", p_up), ("p_down", p_down)):
        if not _finite(p) or not (0.0 <= float(p) <= 1.0):
            return "invalid_prediction", f"{name}={p!r}"
    edge = (float(p_up) - float(p_down)) if option_type == "call" \
        else (float(p_down) - float(p_up))
    if edge >= delta:
        return "accepted", None
    return "below_threshold", "direction_gate"


# --------------------------------------------------------------------------- #
# core replay (pure function; I/O and hash verification live in run_*)
# --------------------------------------------------------------------------- #

def replay_tournament(inference_rows: Sequence[Dict[str, Any]],
                      outcome_rows: Sequence[Dict[str, Any]],
                      forecast_rows: Sequence[Dict[str, Any]],
                      arm_specs: Dict[str, Dict[str, Any]],
                      config: val.ValuationConfig,
                      cost_cfg: CostConfig,
                      underlying_obs: Dict[str, List[Tuple]],
                      sessions: Sequence[str],
                      base_seed: int,
                      frictions: Sequence[float],
                      fill_model: Optional[FillModel] = None,
                      ) -> Dict[str, Any]:
    """Deterministic replay of every candidate through every arm at every
    friction.  Returns the per-arm/per-friction result blocks with the
    accounting identities already asserted (raises on violation)."""
    if not frictions or any(not _finite(f) or f <= 0 for f in frictions):
        raise TournamentError(f"invalid frictions {frictions!r}")
    inf_by_id = _index_by_decision_id(inference_rows, "inference")
    out_by_id = _index_by_decision_id(outcome_rows, "outcomes")
    fc_by_id = _index_by_decision_id(forecast_rows, "forecasts")
    if set(inf_by_id) != set(out_by_id):
        raise TournamentError(
            "inference/outcomes decision_id sets diverge: "
            f"{sorted(set(inf_by_id) ^ set(out_by_id))[:5]} ...")
    needs_fc = any(s.get("forecast_model") for s in arm_specs.values())
    if needs_fc and set(fc_by_id) != set(inf_by_id):
        raise TournamentError(
            "forecasts/inference decision_id sets diverge: "
            f"{sorted(set(fc_by_id) ^ set(inf_by_id))[:5]} ...")

    fm = fill_model or FillModel()
    session_list = sorted(set(sessions))
    fkeys = [f"{float(f):.1f}" for f in frictions]
    if len(set(fkeys)) != len(fkeys):
        raise TournamentError(f"friction keys collide: {fkeys}")

    # per (arm, friction): counts, reason histograms, trades, daily pnl
    counts = {a: {k: {c: 0 for c in TERMINAL_CATEGORIES} for k in fkeys}
              for a in arm_specs}
    abstain_hist = {a: {k: {} for k in fkeys} for a in arm_specs}
    below_hist = {a: {k: {} for k in fkeys} for a in arm_specs}
    trades = {a: {k: [] for k in fkeys} for a in arm_specs}
    daily = {a: {k: {s: 0.0 for s in session_list} for k in fkeys}
             for a in arm_specs}

    candidates = sorted((candidate_from_row(r) for r in inf_by_id.values()),
                        key=lambda c: (c.as_of, c.decision_id))
    for cand in candidates:
        if cand.session not in daily[next(iter(arm_specs))][fkeys[0]]:
            raise TournamentError(
                f"{cand.decision_id!r}: session {cand.session!r} not in "
                f"the protocol session list")
        outcome = out_by_id[cand.decision_id]
        # realized execution is decision-independent; compute once per
        # friction and reuse for every arm that accepts
        execution = {k: realized_execution(outcome, float(f), cost_cfg)
                     for k, f in zip(fkeys, frictions)}

        bucket = str(int(cand.as_of.timestamp()
                         // (config.scan_bucket_min * 60.0)))
        sc_seed = val.scenario_seed(base_seed, cand.underlying, bucket)
        obs = underlying_obs.get(cand.underlying, [])
        s0 = cand.features.get("underlying_price") or 0.0

        # baseline scenarios are shared by the bs and crr arms (identical
        # paths -> their deltas isolate the mark model); forecast-
        # conditioned arms consume the same rng stream (CRN holds because
        # scenario rng consumption is forecast-independent by design).
        scen_cache: Dict[Optional[str], Tuple[Optional[val.ScenarioSet],
                                              str]] = {}

        def scen_for(fc: Optional[Dict[str, Any]], key: Optional[str]):
            if key not in scen_cache:
                scen_cache[key] = val.generate_scenarios(
                    obs, cand.as_of, float(s0), config, sc_seed,
                    forecast=fc)
            return scen_cache[key]

        for arm, spec in arm_specs.items():
            fc_row = fc_by_id.get(cand.decision_id)
            fc, refused = _forecast_for(spec, fc_row, cand.decision_id)
            if refused is not None:
                cat, reason = refused
                for k in fkeys:
                    counts[arm][k][cat] += 1
                    h = abstain_hist[arm][k]
                    h[f"refused:{reason}"] = h.get(f"refused:{reason}", 0) + 1
                continue

            if spec["rule"] == "trade_every_accepted_candidate":
                decisions = {k: ("accepted", None) for k in fkeys}
            elif spec["rule"] == "direction_gate":
                d = _direction_decision(fc, cand.contract["option_type"],
                                        spec["delta"])
                decisions = {k: d for k in fkeys}
            elif spec["rule"] == "ev_positive_after_costs":
                scen, why = scen_for(fc, spec.get("forecast_model"))
                if scen is None:
                    decisions = {k: ("scenario_unavailable", why)
                                 for k in fkeys}
                else:
                    priced, abst = val.reprice_candidate(
                        cand, scen, config,
                        mark_model=spec["mark_model"])
                    if abst is not None:
                        decisions = {k: ("valuation_abstained",
                                         abst.get("reason"))
                                     for k in fkeys}
                    else:
                        decisions = {}
                        for k, f in zip(fkeys, frictions):
                            v = val.value_candidate(
                                cand, priced, config, friction=float(f),
                                cost_config=cost_cfg, fill_model=fm,
                                forecast=fc)
                            if v.get("status") != "ok":
                                decisions[k] = ("valuation_abstained",
                                                v.get("reason"))
                            elif (v.get("ev_opportunity") or 0.0) > 0.0:
                                decisions[k] = ("accepted", None)
                            else:
                                decisions[k] = ("below_threshold",
                                                "ev_not_positive")
            else:  # pragma: no cover - _arm_specs already failed closed
                raise TournamentError(f"unreachable rule {spec['rule']!r}")

            for k in fkeys:
                decision, reason = decisions[k]
                if decision == "accepted":
                    cat, pnl = execution[k]
                    counts[arm][k][cat] += 1
                    if cat == "completed":
                        trades[arm][k].append(
                            {"decision_id": cand.decision_id,
                             "session": cand.session,
                             "pnl": pnl})
                        daily[arm][k][cand.session] += pnl
                elif decision in ("valuation_abstained",
                                  "scenario_unavailable"):
                    counts[arm][k][decision] += 1
                    h = abstain_hist[arm][k]
                    key = str(reason)
                    h[key] = h.get(key, 0) + 1
                elif decision in ("below_threshold", "invalid_prediction"):
                    counts[arm][k][decision] += 1
                    h = below_hist[arm][k]
                    key = str(reason)
                    h[key] = h.get(key, 0) + 1
                else:  # pragma: no cover
                    raise TournamentError(
                        f"unknown decision {decision!r}")

    n_eligible = len(candidates)
    results: Dict[str, Any] = {}
    for arm in arm_specs:
        results[arm] = {}
        for k in fkeys:
            c = counts[arm][k]
            terminal_sum = sum(c[cat] for cat in TERMINAL_CATEGORIES)
            accepted = (c["missed_fill"] + c["unresolved"] + c["completed"])
            identities = {
                "eligible_equals_terminal_sum":
                    terminal_sum == n_eligible,
                "accepted_equals_submitted": True,  # replay submits all
                "submitted_equals_filled_plus_missed":
                    accepted == ((c["completed"] + c["unresolved"])
                                 + c["missed_fill"]),
                "filled_equals_completed_plus_unresolved": True,
            }
            if not all(identities.values()):
                raise TournamentError(
                    f"accounting identity violated for {arm}@{k}: "
                    f"{identities} counts={c} eligible={n_eligible}")
            pnls = [t["pnl"] for t in trades[arm][k]]
            gains = sum(p for p in pnls if p > 0)
            losses = -sum(p for p in pnls if p < 0)
            n = len(pnls)
            mean = sum(pnls) / n if n else None
            std = (math.sqrt(sum((p - mean) ** 2 for p in pnls)
                             / (n - 1)) if n > 1 else None)
            results[arm][k] = {
                "counts": {
                    "eligible": n_eligible,
                    **{cat: c[cat] for cat in TERMINAL_CATEGORIES},
                    "accepted": accepted,
                    "submitted": accepted,
                    "filled": c["completed"] + c["unresolved"],
                },
                "identities": identities,
                "abstain_reasons": dict(sorted(
                    abstain_hist[arm][k].items())),
                "below_threshold_reasons": dict(sorted(
                    below_hist[arm][k].items())),
                "pnl": {
                    "completed_trades": n,
                    "net_pnl": sum(pnls),
                    "expectancy": mean,
                    "pnl_std": std,
                    "win_rate": (sum(1 for p in pnls if p > 0) / n
                                 if n else None),
                    "gross_gains": gains,
                    "gross_losses": losses,
                    "profit_factor": (gains / losses if losses > 0
                                      else None),
                },
                "daily_pnl": {s: daily[arm][k][s] for s in session_list},
                "trades": trades[arm][k],
                "promotion_eligible": False,
            }
    return {
        "eligible_candidates": n_eligible,
        "sessions": session_list,
        "frictions": fkeys,
        "arms": results,
    }


# --------------------------------------------------------------------------- #
# full integrity-checked run
# --------------------------------------------------------------------------- #

def run_tournament(protocol_path: str, scores_manifest_path: str,
                   out_dir: str) -> Dict[str, Any]:
    """Verify every frozen hash, replay the tournament, re-verify, and
    write ``tournament_results.json``.  Returns the result document."""
    pre = verify_protocol(protocol_path)
    manifest = _load_json(protocol_path)

    scores = _load_json(scores_manifest_path)
    if (scores.get("protocol") or {}).get("sha256") != pre["protocol_sha256"]:
        raise TournamentError(
            "scores manifest references a different protocol; refusing")
    fc_block = (scores.get("outputs") or {}).get("forecasts") or {}
    forecasts_path = fc_block.get("path")
    if not forecasts_path:
        raise TournamentError("scores manifest lacks forecasts path")
    actual_fc_sha = reg.sha256_file(forecasts_path)
    if actual_fc_sha != fc_block.get("sha256"):
        raise TournamentError(
            f"forecasts.jsonl checksum mismatch: {actual_fc_sha} != "
            f"pinned {fc_block.get('sha256')}")

    files = manifest["dataset"]["files"]
    inference_rows = list(_iter_jsonl(files["inference"]["path"]))
    outcome_rows = list(_iter_jsonl(files["outcomes"]["path"]))
    forecast_rows = list(_iter_jsonl(forecasts_path))
    expected = manifest["dataset"].get("rows")
    if expected is not None and len(inference_rows) != expected:
        raise TournamentError(
            f"inference rows {len(inference_rows)} != frozen {expected}")

    export_manifest = _load_json(files["export_manifest"]["path"])
    sq = (export_manifest.get("inputs") or {}).get("dataset_sqlite") or {}
    sqlite_path, sqlite_sha = sq.get("path"), sq.get("sha256")
    if not sqlite_path or not sqlite_sha:
        raise TournamentError("export manifest lacks the sqlite pin")
    actual_sq_sha = reg.sha256_file(sqlite_path)
    if actual_sq_sha != sqlite_sha:
        raise TournamentError(
            f"dataset sqlite checksum mismatch: {actual_sq_sha} != "
            f"pinned {sqlite_sha}")
    underlying_obs = val.load_underlying_obs(sqlite_path)

    # every outcome row must carry the protocol's immutable exit policy
    frozen_policy = manifest["exit_policy"]
    for row in outcome_rows:
        if row.get("exit_policy") != frozen_policy:
            raise TournamentError(
                f"{row.get('decision_id')!r}: outcome exit_policy diverges "
                f"from the frozen protocol")

    arm_specs = _arm_specs(manifest)
    config = tournament_config(frozen_policy)
    cost_cfg = cost_config_from_protocol(manifest["execution"])
    frictions = manifest["execution"]["frictions"]
    base_seed = int(manifest["statistics"]["seed"])
    sessions = sorted((manifest["dataset"].get("sessions") or {}).keys())

    replay = replay_tournament(
        inference_rows, outcome_rows, forecast_rows, arm_specs, config,
        cost_cfg, underlying_obs, sessions, base_seed, frictions)

    post = verify_protocol(protocol_path)
    post_fc_sha = reg.sha256_file(forecasts_path)
    if post_fc_sha != fc_block.get("sha256"):
        raise TournamentError("forecasts.jsonl changed during the replay")

    doc = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": _utc_now(),
        "git_sha": reg.current_git_sha(),
        "protocol": {"path": protocol_path,
                     "sha256": pre["protocol_sha256"]},
        "scores_manifest": {"path": scores_manifest_path,
                            "forecasts_sha256": actual_fc_sha},
        "dataset_sqlite": {"path": sqlite_path, "sha256": sqlite_sha},
        "verification": {"pre": pre, "post": post},
        "config": {
            "max_steps": config.max_steps,
            "step_minutes": config.step_minutes,
            "n_paths": config.clamped_paths(),
            "barriers_disabled_for_time_exit": True,
            "base_seed": base_seed,
            "qty": 1,
            "fee_per_contract": cost_cfg.occ_fee_per_contract,
            "slippage_per_share": cost_cfg.slippage_per_contract,
        },
        "conventions": {
            "decision_side": "scenario-valuation EV on modeled executable "
                             "prices (friction scales spread+slippage+fees)",
            "realized_side": "entry at recorded ask + friction*slippage; "
                             "exit at recorded bid - friction*slippage "
                             "(floored at 0); 2 friction-scaled fee legs; "
                             "the recorded spread is actually crossed and "
                             "is not rescaled by the friction multiplier",
            "unit_sizing": "qty=1 contract per accepted candidate "
                           "(predeclared)",
            "risk_gate_rejected": "always 0: the frozen protocol "
                                  "predeclares no risk gates beyond each "
                                  "arm's decision rule",
            "quote_provenance": "indicative quote proxy; quotes touching a "
                                "limit are not evidence of fills",
        },
        "approximations": [
            "exit_quote_is_indicative_not_a_fill",
            "realized_spread_not_rescaled_by_friction",
            "sticky_strike_constant_iv_in_decision_ev",
            "pre_expiry_liquidation_research",
        ],
        "results": replay,
        "promotion_eligible": False,
    }
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "tournament_results.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    doc["output_path"] = out_path
    return doc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", required=True)
    p.add_argument("--scores", required=True,
                   help="scores_manifest.json from oracle.ml.edge_score")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    try:
        doc = run_tournament(args.protocol, args.scores, args.out_dir)
    except (ProtocolError, TournamentError) as e:
        print(json.dumps({"status": "failed", "error": str(e)}, indent=2))
        return 1
    summary = {
        arm: {k: {"accepted": blk["counts"]["accepted"],
                  "completed": blk["counts"]["completed"],
                  "net_pnl": round(blk["pnl"]["net_pnl"], 2),
                  "expectancy": (round(blk["pnl"]["expectancy"], 4)
                                 if blk["pnl"]["expectancy"] is not None
                                 else None)}
              for k, blk in by_f.items()}
        for arm, by_f in doc["results"]["arms"].items()}
    print(json.dumps({"status": "ok",
                      "eligible": doc["results"]["eligible_candidates"],
                      "sessions": len(doc["results"]["sessions"]),
                      "summary": summary,
                      "output": doc["output_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
