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
  --paper-orders EXPORT/orders_all.csv \
  --paper-activities EXPORT/account_activities.csv \
  --out evidence_capture/morning_exits.json
```

Use the existing forward quote poller in observation mode (5-second cadence)
and build the feature dataset from the **same ledger**, including training
sessions before the evaluation period. The optional paper orders and activities CSVs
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
| Current vs patient | Same long call/put, entry, quantity, bid-triggered hard stop, trailing stop and horizon. Current uses the frozen target. Patient removes that target. Both replay Oracle's shared quote-based exit function, with trailing armed at the recorded paper threshold (legacy default zero). Dynamic regime overrides, partial profit-taking, rolls and other scheduler actions are outside this controlled comparison; actual paper fills have their own section. |
| Morning vs afternoon | Morning is the first 30 minutes after the open. Afternoon begins at noon Eastern. Both require room before the exchange close for entry TTL, a full 60-minute hold and a 10-second observation tolerance. Force exit at the first valid observation at/after 60 minutes from fill. |
| Liquidity | Tight means a decision-time spread of at most 5% of the option midpoint. Compare patient alone, morning alone on patient, tight alone on patient, and tight within morning. The threshold is fixed before results. |
| Entry and capacity | Run market and 30-second EV-capped limit entries separately. Use the last fresh observed decision quote. Entry requires displayed size, and each side pays modeled fees. A limit touch models a fill; a miss requires continuous coverage until expiry. Model risk capacity separately for each selector/entry type: five slots and $100,000 of cash. Reserve the base debit through the common holding window, with no slot replacement or gain reinvestment across exit/filter comparisons. |
| Costs and coverage | 1.0× crosses the actual observed bid/ask with Oracle's modeled slippage and fees. 1.5× charges another half of the measured midpoint-to-fill costs and fees on the same fills. This is a fixed-fill cost sensitivity, not a new prediction of queue behavior. Count stop overshoot in dollars. Stale, synthetic, missing-depth, or gapped paths leave outcomes unresolved; a truncated tape never supplies a time exit. |
| Outputs | Net dollars per session (verified zero-trade sessions included), resolved dollars per closed fill, per-session P&L, paired deltas, skips, misses, unresolved counts, and exact paper fill reconciliation when supplied. An unknown entry can affect shared capacity; full-window figures are withheld for that book. |

### Forward collection and the primary comparison

Use the existing `ENABLE_DECISION_LEDGER=1` on the paper scheduler and the
5-second observation poller described in [forward evidence capture](forward_evidence_capture.md).
A new paper intent freezes the contract, quote, intended quantity and exit
rules after risk approval and before the broker POST. The linked episode,
client order ID, broker acknowledgements, partial fills, cancellations and
exit orders share that decision identity. The original volume survives a
partial fill. A transport failure can leave an intent unresolved. Supplying
the same account's full `orders_all.csv` recovers late statuses or lost
acknowledgements by exact identity. The activities audit determines after-fee
profit independently. Historical snapshots still support the original
quote replay.

**The primary test uses baseline market entries in the first 30 minutes.**
For each identical entry the control sells at its frozen target and the patient
exit lets the winner run. Both keep the same hard and trailing stops. The
report compares them twice, first at observed quote ticks and then at actual
scheduler check times. Every primary entry must link to an armed entry scan.
A recorded check for that decision takes precedence. A position that would
have outlived its paper counterpart uses the recorded monitoring sweep as its
next opportunity. Failed sweeps leave missing evidence. On each check the
trigger sees the last available fresh bid. The simulated sale uses the first
usable quote after the execution latency, with displayed depth, slippage and
fees. The time exit occurs at the first recorded check on or after 60 minutes,
within the session. Cash and slots are reserved in common through that check.

**Read the daily capture counts first.** The CLI prints scheduled scans, armed
morning windows, pre-submit intents linked to scans, complete 60-minute quote
paths and fully paired morning exits. For a quick daily run omit `--dataset` to
skip GBM fitting. A verified zero-trade morning contributes zero. A day with
no recorded armed morning window, a failed scan, lost intent, unverified
calendar, or unresolved eligible pair cannot produce a full-window verdict.
The `primary_morning` section gives absolute net dollars for each exit under
1.0× and 1.5× friction, the paired dollars-per-session difference with a 95%
bootstrap interval resampling sessions, and the best session's contribution
and total gain with it removed. Partial-window statistics name their scope.

The verdict uses Oracle's existing promotion criteria. The evidence floors
are 60 verified forward sessions, 200 resolved morning opportunities and 100
distinct, exactly reconciled, fee-backed paper positions at the intended
quantity on the paired cohort. A fully observed market depth miss counts as
a resolved no-fill opportunity. Simulated fills never meet the paper-fill
floor. The patient policy must have positive expectancy, a positive paired
95% lower bound and positive absolute net P&L under 1.5× costs, as well as
clear the existing profit factor and Sharpe thresholds. An eligible result
requires human review. No report can activate a trading rule.
