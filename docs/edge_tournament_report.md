# Executable Edge Tournament — SPY 60m Research Report

**Status: preregistered negative result.** No challenger arm demonstrates a
statistically supported improvement over the frozen control, and no arm has a
positive Bonferroni-corrected lower bound on absolute profitability.
**No arm is promotion-eligible. Nothing in this report authorizes any
challenger to trade live.**

- Branch: `research/executable-edge-tournament` (PR #4)
- Protocol frozen at git `455030eb` (exporter) / scored and replayed at
  `f2ee2820`; protocol file sha256
  `1cf0f59e837ec4495557f41466de6d5d124ede126b1e5f0d9d1488f7a06f2b19`
- Evaluation window: 2026-11-27 .. 2026-12-07 (7 trading sessions, SPY only)
- Machine-readable companion: `docs/edge_tournament_report.json` (all 33
  intervals, per-arm results, gate evaluation, pinned artifact hashes)
- Written: 2026-12-09

---

## 1. Objective

Measure whether any of five challenger decision rules — Black-Scholes EV
gating, American CRR EV gating, frozen-MLP forecast-conditioned EV gating,
frozen-GBM direction gating, and a predeclared ensemble — would have produced
**positive out-of-sample net expectancy after realistic execution costs** on
the same opportunity set the live Oracle pipeline actually traded, and
whether any of them improves on the frozen control (replaying the pipeline's
own recorded decisions unmodified).

Negative research results are acceptable. Invalid research results are not.
Every stage therefore fails closed on any integrity violation.

## 2. Pipeline and integrity controls

Five stages, each re-verifying every pinned hash before and after it runs
(`oracle/ml/edge_protocol.py::verify_protocol`):

1. **Export** (`oracle/ml/edge_dataset.py`) — point-in-time export of the 201
   accepted SPY candidates from the recorded decision log
   (`artifacts/oracle4/dataset_bt1207.sqlite`, sha256 `40534e8b…4c745d`).
   Temporal integrity enforced: tz-aware UTC only, feature timestamps ≤
   decision timestamp, latency-respecting entry quotes (2 s), max quote age
   120 s, duplicate-ID rejection, exact OCC contract identity, no synthetic
   outcomes. The inference file (features only) is written separately from
   the outcomes file; predictions are frozen before any join with outcomes.
2. **Protocol freeze + scoring** (`edge_protocol.py`, `edge_score.py`) — an
   immutable manifest (`artifacts/edge/protocol_spy_60m.json`) pins dataset
   hashes, model checksums, arms, decision rules, execution assumptions,
   frictions, promotion gates (disabled) and the full statistics plan
   **before** the first model scores a row. All three frozen models
   (`mlp_60m_v2`, `gbm_60m_edge_v1`, `ensemble_60m_edge_v1`) are loaded
   through the checksum-verified registry with train-overlap and staleness
   guards; 201/201 forecasts available from each, zero refusals. Refusals,
   had they occurred, are recorded verbatim and never substituted.
3. **Tournament replay** (`edge_tournament.py`) — every arm sees the
   identical opportunity set (201 candidates), identical scenario paths
   (common random numbers, seeds derived from the protocol seed), identical
   IV calibration, exit rules (60 m time exit) and execution assumptions.
   Fills use the existing conservative execution simulation (quote touching
   a limit is not a fill). Per-arm, per-friction abstention accounting with
   mutually exclusive terminal categories and machine-checked identities
   (eligible = refused + invalid + scenario_unavailable + valuation_abstained
   + below_threshold + risk_gate_rejected + missed_fill + unresolved +
   completed). All identities hold in the real run; the only nonzero
   abstention category is `below_threshold`.
4. **Statistics** (`edge_statistics.py`) — see §5.
5. **Promotion-gate evaluation** (`edge_promotion.py`) — see §6. Evaluation
   only; it has no code path that promotes, and refuses any protocol whose
   gate block has `enabled: true`.

### Leakage control (purging/embargo)

- Models trained on sessions 2026-11-04 .. 2026-11-17 (GBM holdout exclusion
  explicitly covers 2026-11-18 .. 2026-12-07).
- Evaluation sessions are 2026-11-27 .. 2026-12-07: a 9-calendar-day embargo
  separates the last training session from the first evaluation session.
- The registry loader independently rejects any train/eval session overlap.

### Execution assumptions

- Fee $0.65/contract/leg, slippage $0.01/share, contract multiplier 100.
- Three preregistered friction multipliers: **1.0x, 1.5x, 2.0x** applied to
  both slippage and fees.
- Entry at latency-adjusted quote (buy at ask + slippage), exit at the 60 m
  time-exit quote (sell at bid − slippage), per the frozen exit policy
  (latency 2 s, max entry wait 180 s, max exit wait 900 s).

## 3. Dataset

| | |
|---|---|
| Underlying | SPY options (0–30 DTE candidates from the live pipeline) |
| Rows | 201 accepted candidates (kind=`candidate`) |
| Sessions | 2026-11-27 (2), 11-30 (40), 12-01 (36), 12-02 (40), 12-03 (4), 12-04 (33), 12-07 (46) |
| Inference sha256 | `0a1da4526cacfa…63951767` |
| Outcomes sha256 | `721af901f8ebb5…3533c4f0` |
| Forecasts sha256 | `f8b9718027f7f0…02faf71f` (201 rows × 3 models, 0 refusals) |

## 4. Tournament results (per-trade expectancy, net of frictions)

All 201 candidates were eligible for every arm at every friction; all
accepted trades filled and completed (no missed fills, no unresolved).

| Arm | f | Accepted | Expectancy $/trade | Net P&L $ | PF | Win rate |
|---|---|---:|---:|---:|---:|---:|
| control | 1.0 | 201 | −5.94 | −1193.30 | 0.818 | 0.393 |
| control | 1.5 | 201 | −7.59 | −1524.95 | 0.774 | 0.393 |
| control | 2.0 | 201 | −9.24 | −1856.60 | 0.733 | 0.373 |
| black_scholes | 1.0 | 35 | −12.50 | −437.50 | 0.761 | 0.400 |
| black_scholes | 1.5 | 14 | −13.16 | −184.30 | 0.710 | 0.429 |
| black_scholes | 2.0 | 9 | +3.62 | +32.60 | 1.098 | 0.444 |
| crr | 1.0 | 53 | −10.96 | −580.90 | 0.760 | 0.415 |
| crr | 1.5 | 31 | −8.69 | −269.45 | 0.835 | 0.452 |
| crr | 2.0 | 14 | −14.81 | −207.40 | 0.681 | 0.429 |
| neural_network | 1.0 | 78 | **+0.19** | +14.60 | 1.005 | 0.462 |
| neural_network | 1.5 | 78 | −1.46 | −114.10 | 0.964 | 0.462 |
| neural_network | 2.0 | 78 | −3.11 | −242.80 | 0.926 | 0.449 |
| lightgbm | 1.0 | 20 | −8.65 | −173.00 | 0.816 | 0.500 |
| lightgbm | 1.5 | 20 | −10.30 | −206.00 | 0.784 | 0.500 |
| lightgbm | 2.0 | 20 | −11.95 | −239.00 | 0.754 | 0.500 |
| ensemble | 1.0 | 35 | −12.50 | −437.50 | 0.761 | 0.400 |
| ensemble | 1.5 | 14 | −13.16 | −184.30 | 0.710 | 0.429 |
| ensemble | 2.0 | 9 | +3.62 | +32.60 | 1.098 | 0.444 |

Non-accepted candidates were all `below_threshold` (EV ≤ 0 after costs, or
direction gate not met); zero forecast refusals, zero invalid predictions,
zero scenario failures, zero risk-gate rejections.

### Note: ensemble ≡ black_scholes (investigated, legitimate)

The ensemble arm's results are identical to the Black-Scholes arm at every
friction. This was investigated as a potential caching bug and cleared:
the ensemble's rv-scale conditioning does perturb the scenario set (verified
on 40 candidates — all 40 differ from baseline, max relative mark difference
≈ 1.5%, rv_forecast ≈ 0.00286, zero conditioning fallbacks), but the
perturbation is too small to flip the sign of EV-after-costs on any of the
201 candidates. With identical accept/reject decisions, realized P&L is
identical by construction (same fills, same exits). The ensemble lacks a
shared member quantile ladder, so quantile remapping is skipped by
preregistered design (`rv_scale_only`) and only the small rv-scale channel
remains.

## 5. Statistical validation

Method (preregistered in the frozen protocol, `statistics` block):

- **Paired session-block bootstrap vs the frozen control.** Resampling unit
  = trading session; zero-trade sessions contribute $0.00 and are included.
- One resample-index matrix (20,000 × 7) drawn from seed 42 and shared by
  every interval, so pairing is preserved across arms and frictions and the
  run is bit-deterministic.
- Family = **33 comparisons** (5 challengers × 3 frictions paired + 6 arms ×
  3 frictions absolute), **Bonferroni-corrected across the full family**:
  per-interval tail = 0.05 / 66 ≈ 7.58e-4.
- Statistic: mean daily P&L (absolute) / mean daily challenger−control delta
  (paired). Percentile intervals on the empirical draws.

### Paired deltas vs control (mean daily $, 99.848% CIs)

| Challenger | f=1.0 | f=1.5 | f=2.0 |
|---|---|---|---|
| black_scholes | +107.97 [−448.86, +760.97] | +191.52 [−333.99, +832.96] | +269.89 [−287.09, +933.63] |
| crr | +87.49 [−344.94, +741.74] | +179.36 [−342.82, +830.19] | +235.60 [−287.09, +896.94] |
| neural_network | +172.56 [−245.03, +749.87] | +201.55 [−212.86, +805.74] | +230.54 [−194.00, +861.60] |
| lightgbm | +145.76 [−496.91, +784.40] | +188.42 [−464.43, +832.96] | +231.09 [−436.14, +894.11] |
| ensemble | +107.97 [−448.86, +760.97] | +191.52 [−333.99, +832.96] | +269.89 [−287.09, +933.63] |

Every paired point estimate is positive — mostly because every challenger
trades far less than the control and thereby avoids part of the control's
losses — but **every interval crosses zero**. `paired_improvements_supported
= []`.

### Absolute profitability (mean daily $, 99.848% CIs)

| Arm | f=1.0 | f=1.5 | f=2.0 |
|---|---|---|---|
| control | −170.47 [−766.83, +298.83] | −217.85 [−831.89, +250.74] | −265.23 [−888.14, +210.34] |
| black_scholes | −62.50 [−253.93, 0.00] | −26.33 [−153.69, +36.75] | +4.66 [−139.43, +197.57] |
| crr | −82.99 [−318.71, 0.00] | −38.49 [−183.11, 0.00] | −29.63 [−163.83, +26.14] |
| neural_network | +2.09 [−179.71, +152.11] | −16.30 [−217.43, +108.74] | −34.69 [−255.14, +65.37] |
| lightgbm | −24.71 [−339.23, +215.66] | −29.43 [−360.91, +213.77] | −34.14 [−382.60, +211.89] |
| ensemble | −62.50 [−253.93, 0.00] | −26.33 [−153.69, +36.75] | +4.66 [−139.43, +197.57] |

`absolute_positive_lower_bounds = []`. No arm — control included — shows
statistically supported profitability at any friction.

## 6. Promotion gate evaluation

Gates are preregistered in the protocol with `enabled: false` (no
auto-promotion). They are evaluated mechanically by
`oracle/ml/edge_promotion.py` (stage 6 in §9), which re-verifies every
integrity pin before and after it runs, refuses any protocol with
`enabled: true`, and can only emit `insufficient_evidence`,
`do_not_promote`, or `eligible_pending_human_review` — there is no code
path that promotes anything. Real-run verdicts
(`artifacts/edge/promotion_spy_60m/promotion_report.json`): **all five
challengers `insufficient_evidence`** (0 forward paper sessions on
record); gates passed — neural_network 1/7 (only
`oos_expectancy_positive`), every other arm 0/7; `promotion_performed:
false`, `auto_promotion: "disabled_by_protocol"`.

Gate-by-gate summary against the frozen results:

| Gate | Requirement | Best challenger showing | Pass? |
|---|---|---|---|
| oos_expectancy_positive | > 0 at baseline friction | neural_network +$0.19 @1.0x | YES (nn only; marginal) |
| absolute_ci_lower_positive | corrected lower bound > 0 | none (max lower bound $0.00) | **NO** |
| paired_ci_vs_control_lower_positive | corrected lower bound > 0 | none | **NO** |
| profit_factor_min 1.2 | PF > 1.2 | 1.098 (bs/ensemble @2.0x) | **NO** |
| positive_at_friction 1.5 | expectancy > 0 at 1.5x | all negative at 1.5x | **NO** |
| min_completed_trades 200 | ≥ 200 OOS completed | 78 (neural_network) | **NO** |
| min_forward_paper_sessions 30 | ≥ 30 forward paper sessions | 0 | **NO** |

**Result: no challenger passes. `promotion_eligible` is `false` in every
artifact and hardwired `false` in the statistics output.**

## 7. Findings

1. **The frozen control loses money on this window** (−$5.94/trade at 1.0x,
   PF 0.818, win rate 39%), consistent with the Arc-2 negative
   profitability evidence.
2. **Every challenger reduces losses by trading less**, but none shows a
   statistically supported improvement after the full 33-way Bonferroni
   correction — all 15 paired intervals cross zero.
3. **The neural-network EV gate is the most interesting arm**: it accepts
   78/201 trades with near-zero expectancy (+$0.19/trade at 1.0x, PF 1.005)
   and the narrowest intervals, but this is indistinguishable from zero and
   turns negative at 1.5x friction.
4. **Nominal positive cells are multiplicity artifacts**: bs/ensemble @2.0x
   (+$3.62/trade on only 9 trades) is exactly the kind of cell the
   preregistered correction exists to discount.
5. **The ensemble arm adds nothing over Black-Scholes** on this dataset
   (identical decisions; see §4 note).

## 8. Limitations

- **Severe power limitation**: 7 sessions / 201 candidates vs a
  ≥200-completed-trades gate per challenger; the best challenger completed
  78. Session-level bootstrap with n=7 produces very wide intervals; the
  study cannot detect effects smaller than roughly ±$200/day.
- Single underlying (SPY), single horizon (60 m time exit), 11 calendar
  days in one market regime.
- Entry/exit quotes are indicative NBBO snapshots (`indicative_latest`), not
  guaranteed executable; the fill model is conservative (touch ≠ fill) but
  queue dynamics are not modeled.
- IV calibration and scenario generation share one engine across arms by
  design; model-specific scenario machinery could behave differently.
- The ensemble is limited to rv-scale conditioning by construction (no
  shared quantile ladder); a quantile-capable ensemble was out of scope and
  must not be tuned post hoc against this dataset.

## 9. Reproducibility

All stages are deterministic given the frozen artifacts. Exact commands:

```bash
# 1. Export (writes artifacts/edge/export_spy_60m/)
python -m oracle.ml.edge_dataset artifacts/oracle4/dataset_bt1207.sqlite \
  --ticks server_data/2026-12-07/quote_ticks \
  --out artifacts/edge/export_spy_60m --underlying SPY

# 2. Freeze protocol (writes artifacts/edge/protocol_spy_60m.json)
python -m oracle.ml.edge_protocol build \
  --registry artifacts/oracle4/registry.json \
  --export-dir artifacts/edge/export_spy_60m \
  --out artifacts/edge/protocol_spy_60m.json

# 2b. Verify the frozen protocol at any time
python -m oracle.ml.edge_protocol verify artifacts/edge/protocol_spy_60m.json

# 3. Frozen scoring (writes artifacts/edge/scores_spy_60m/)
python -m oracle.ml.edge_score --protocol artifacts/edge/protocol_spy_60m.json \
  --out-dir artifacts/edge/scores_spy_60m

# 4. Tournament replay (writes artifacts/edge/tournament_spy_60m/)
python -m oracle.ml.edge_tournament --protocol artifacts/edge/protocol_spy_60m.json \
  --scores artifacts/edge/scores_spy_60m/scores_manifest.json \
  --out-dir artifacts/edge/tournament_spy_60m

# 5. Statistics (writes artifacts/edge/statistics_spy_60m/statistics.json)
python -m oracle.ml.edge_statistics \
  --tournament artifacts/edge/tournament_spy_60m/tournament_results.json \
  --protocol artifacts/edge/protocol_spy_60m.json \
  --out-dir artifacts/edge/statistics_spy_60m

# 6. Promotion-gate evaluation (writes artifacts/edge/promotion_spy_60m/;
#    evaluation only — no code path can promote anything)
python -m oracle.ml.edge_promotion \
  --statistics artifacts/edge/statistics_spy_60m/statistics.json \
  --tournament artifacts/edge/tournament_spy_60m/tournament_results.json \
  --protocol artifacts/edge/protocol_spy_60m.json \
  --out-dir artifacts/edge/promotion_spy_60m

# Tests (801 passed total)
python -m pytest tests/test_edge_dataset.py tests/test_edge_pricing.py \
  tests/test_edge_protocol.py tests/test_edge_statistics.py \
  tests/test_edge_tournament.py tests/test_edge_promotion.py \
  tests/test_oracle4_*.py -p no:asyncio -q                                 # 411 passed
python -m pytest tests/test_oracle401_*.py -p no:asyncio -q                # 232 passed
python -m pytest tests/test_oracle402_*.py tests/test_oracle_lab_study.py \
  -p no:asyncio -q                                                         # 158 passed
```

Pinned artifact hashes (sha256):

| Artifact | sha256 |
|---|---|
| protocol_spy_60m.json | `1cf0f59e837ec4495557f41466de6d5d124ede126b1e5f0d9d1488f7a06f2b19` |
| inference.jsonl | `0a1da4526cacfa674a7084ab048f5c19331ccf9a14565805250a49ef63951767` |
| outcomes.jsonl | `721af901f8ebb5f00f1133a8d39588fad74c14de90187503a81d9a1c3533c4f0` |
| forecasts.jsonl | `f8b9718027f7f08846e712ac2dfb371242520286a367c08da8ccd50502faf71f` |
| tournament_results.json | `8110fc5d7be177c8e87a8c1fd2eaa3880c592f5e9a882cfd6512ca0288cf2bda` |
| statistics.json | `1c3442847ae9498597f6534d49c25fa8588c65cc9763c70ee72e673ac95169ce` |
| dataset_bt1207.sqlite | `40534e8b974b1f0ec4d9f3564b1558af927474374d7c116c8f9074f15b4c745d` |

Research artifacts live under `artifacts/` and are intentionally not
committed; the hashes above pin the exact frozen runs this report describes.

## 10. Deployment and rollback

This branch is **research/shadow-mode only**. It adds the six `edge_*`
research modules, their tests and this report; it does not modify the live
trading loop, order placement, risk gates, the model registry contents, or
any configuration the production services read. Deploying it does not
authorize any challenger to trade live.

- Production SHA before this work (rollback target): **`ace2d66`**.
- Rollback procedure: `git checkout ace2d66` (or `git revert` the merge
  commit) in the production checkout. No schema migrations, no state to
  unwind — research artifacts under `artifacts/` are untracked and inert.
- The position-managing services (`run_alpaca_intraday.py`,
  `oracle_dashboard.py`) must not be blindly restarted on deploy; this
  branch changes nothing they import at runtime.

## 11. Conclusion and next steps

The tournament infrastructure is validated and the preregistered study
returned an **honest negative**: no challenger demonstrates positive
out-of-sample net expectancy after costs with statistical support, and none
is promotion-eligible. Before any promotion question can be revisited:

1. Accumulate ≥ 30 forward paper sessions and ≥ 200 completed OOS trades per
   challenger under the same frozen protocol (no retraining, no threshold
   changes).
2. Re-run this exact pipeline on the extended window; the family and
   correction remain as preregistered.
3. Any new arm or modified threshold requires a **new** frozen protocol and
   a fresh dataset — this window is now spent for those decisions.
