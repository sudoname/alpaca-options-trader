# Profitability validation (research only)

Run these against one timestamped, future export. Nothing here places orders
or changes the live profit gate. Keep the original export immutable.

## 1. Exact broker outcome audit

```
python -m oracle.ml.broker_truth \
  --ledger EXPORT/research_ledger.db \
  --activities EXPORT/account_activities.csv \
  --history EXPORT/trading_history.json \
  --out REPORTS/broker_truth.json
```

The ledger's decision ID and entry/exit broker order IDs must identify the
order. Each fill must have a unique activity ID, direction, quantity, price,
and symbol. Order-linked fee rows must cover both orders. Only equal entry
and exit quantities and complete order-linked fees enter
`fill_backed_after_order_fees` and `sum_after_order_fees`. Missing fee links
produce `fill_backed_fee_unknown`; legacy history P&L can only produce
`mark_derived`; open/partial/ambiguous positions remain `unresolved` with
`unmatched_qty`. Unallocated account fees are reported separately. A missing
fee link cannot be assumed to mean a zero fee.

The June account export in this repository predates the current research
ledger. Its fee rows may not identify orders; it cannot establish exact
per-decision after-fee P&L merely by symbol and time.

## 2. Corrected GBM versus frozen baseline

```
python -m oracle.ml.profitability_research \
  --dataset EXPORT/dataset_bt1121.sqlite \
  --execution-calibration EXPORT/execution_calibration.json \
  --valuation EXPORT/valuation.json \
  --out-dir REPORTS/gbm_corrected
```

The valuation selection is optional. The executable requires measured entry
friction and stop overshoot fields, the pinned LightGBM version, parity,
accounting of every baseline opportunity, and the ordinary promotion gate.
Missing predictions are abstentions; positive paired improvement and positive
absolute after-cost P&L are separate fields. No prior 4.0.2 artifact is
substituted. `INSUFFICIENT_DATA` or `DEPENDENCY_UNAVAILABLE` is not a result.
This replay uses previously traded outcomes, including mark-derived paper
outcomes, and cannot infer a trade's unobserved counterfactual return.

## 3. Entry and exit quote study

```
python -m oracle.ml.paired_execution \
  --candidates EXPORT/candidates.jsonl \
  --quotes-dir EXPORT/option_quotes \
  --out REPORTS/paired_execution.json
```

Each candidate row requires `decision_id`, `decision_time` (timezone aware),
`symbol`, positive integer `qty`, `gross_expected_value` (total dollars),
and `levels` with `stop_loss_percent`/`take_profit_percent` (plus optional
`trailing_stop_distance`). Optional `limit_expiry_s` defaults to 30 seconds.
Provide one `<symbol>.jsonl` quote series with `ts`, `bid`, `ask`, sizes,
`quote_age_s`, and provenance. Preserve every future candidate, including
those with no limit fill. The market order uses the first quote after modeled
arrival; the limit uses the EV cap on the decision quote and may be counted
as missed only with sufficient full-TTL quote coverage. Both entries use the
same exit rules, sell at observed bid minus slippage, and charge entry/exit
fees once. Stop overshoot is recorded. Open/partial exits have no realized
P&L. The cap touch at the ask with displayed depth is **a modeled scenario**:
without order queue or actual order IDs it is not proof of a limit fill.

## 4. IV/RV credit spread paper gate

```
IVRV_FEE_PER_CONTRACT_SIDE=0.02 python iv_rv_experiment.py --status
```

Use an observed or conservative positive fee per leg per side. Without a
fee setting, complete leg data, and at least 40 settled trades, the gate
cannot pass. Intrinsic expiration settlement does not resolve assignment,
early exit, or broker fill risk. See `IVRV_EXPERIMENT.md` for the rule.

## 5. Morning exits on matched option decisions

Run this offline against a snapshot of the **paper** ledger and its corresponding
quote observations. The entry clock starts when the candidate snapshot was
available. Some legacy snapshots were recorded after order submission or a
partial fill. This is a new hypothetical entry using the recorded size at that
time. The audit of actual paper orders uses exact broker identities separately.

```bash
python -m oracle.ml.morning_exits \
  --ledger EXPORT/research_ledger.db --quotes-dir EXPORT/quote_ticks \
  --calendar EXPORT/sessions.json --dataset EXPORT/dataset.sqlite \
  --paper-activities EXPORT/account_activities.csv \
  --out evidence_capture/morning_exits.json
```

Use the existing forward quote poller in observation mode (5-second cadence)
and build the feature dataset from the **same ledger**, including training
sessions before the evaluation period. The optional paper activities CSV
must come from the same paper account. Keep the standard pinned research
LightGBM for the GBM comparison. An unavailable model or no matching
predictions is reported explicitly; the baseline can still be evaluated.

Supply the exchange calendar for the evaluation window as JSON, for example
`[{"date":"2026-12-08","open":"09:30","close":"16:00","capture_complete":true}]`.
Use exchange-local hours including early closes. Include **every** session,
including days without trades. Set `capture_complete` to true only for a
completed session with confirmed decision collection. An outage or an
unverified session makes full-window P&L unknown. Earlier dates can be run
as a separate retrospective cohort. December 8, 2026 is the first full
forward session. Existing Oracle holdout dates are excluded.

| Comparison | Protocol |
|---|---|
| Selection | Reuse the first recorded smart-trader candidate per decision. Keep baseline rejects. The GBM is the corrected, purged walk-forward direction gate with exact decision, feature snapshot and contract joins. A missing or late prediction abstains. |
| Current vs patient | Same long call/put, entry, quantity, bid-triggered hard stop, trailing stop and horizon. Current uses the frozen target. Patient removes that target. Both replay Oracle's shared quote-based exit function, with trailing armed on the first profitable tick. Dynamic regime overrides, partial profit-taking, rolls and other scheduler actions are outside this controlled comparison; actual paper fills have their own section. |
| Morning vs afternoon | Morning is the first 30 minutes after the open. Afternoon begins at noon Eastern. Both require room before the exchange close for entry TTL, a full 60-minute hold and a 10-second observation tolerance. Force exit at the first valid observation at/after 60 minutes from fill. |
| Liquidity | Tight means a decision-time spread of at most 5% of the option midpoint. Compare patient alone, morning alone on patient, tight alone on patient, and tight within morning. The threshold is fixed before results. |
| Entry and capacity | Run market and 30-second EV-capped limit entries separately. Use the last fresh observed decision quote. Entry requires displayed size, and each side pays modeled fees. A limit touch models a fill; a miss requires continuous coverage until expiry. Model risk capacity separately for each selector/entry type: five slots and $100,000 of cash. Reserve the base debit through the common holding window, with no slot replacement or gain reinvestment across exit/filter comparisons. |
| Costs and coverage | 1.0× crosses the actual observed bid/ask with Oracle's modeled slippage and fees. 1.5× charges another half of the measured midpoint-to-fill costs and fees on the same fills. This is a fixed-fill cost sensitivity, not a new prediction of queue behavior. Count stop overshoot in dollars. Stale, synthetic, missing-depth, or gapped paths leave outcomes unresolved; a truncated tape never supplies a time exit. |
| Outputs | Net dollars per session (verified zero-trade sessions included), resolved dollars per closed fill, per-session P&L, paired deltas, skips, misses, unresolved counts, and exact paper fill reconciliation when supplied. An unknown entry can affect shared capacity; full-window figures are withheld for that book. |

The primary comparison is patient vs current on the same entries. Compare
morning and tight-spread variants separately before interpreting the combined
variant. Evaluate positive absolute dollars per session and improvement over
control under both cost levels on fresh sessions. Indicative quotes and limit
touches remain simulations. The study never promotes a policy.
