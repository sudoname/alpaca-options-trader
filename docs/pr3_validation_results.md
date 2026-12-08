# Oracle PR 3: validation results summary

Research only. Executed 2026-12-08 (pre-open) against immutable private
server exports (retrospective data through 2026-12-07). The forward morning
cohort (first forward session 2026-12-08) was not touched. Raw evidence
(ledgers, quote tapes, per-decision reports) is private and not committed;
this file records aggregate verdicts only.

## Headline verdict

**INSUFFICIENT_EVIDENCE — promotion remains BLOCKED.** No strategy variant
demonstrates sustainable positive out-of-sample net expectancy after
realistic execution costs. The deployed abstain/no-trade challenger policy
is supported by every lens run below. No trading rule was activated; no
gate was weakened; all protocols and frozen models were preserved.

## Lens-by-lens outcomes

| Lens | Outcome |
|---|---|
| Broker truth (exact order/fee identity) | 31 fill-backed paper round trips, pre-fee −$3,343.00; account-level fees ($49.24) cannot be allocated per order, so exact after-fee per-decision P&L is correctly reported as unknown. All-puts cohort, 12W/19L. |
| Blocked-decision counterfactuals (executable quote replay) | Negative at every horizon (15m/30m/60m/EOD). The legacy midpoint method overstated outcomes by ≈ +$48/trade; midpoints are not executable. |
| Model tournament (frozen gates) | Only `gbm_gated` is positive at 1.0× friction (+$20.88) and it fails C3/C4/C5/C6/E1/E3; it does not survive even 1.25× friction (−$153.39). Neural variants are harmful. Paired bootstrap CI spans zero. |
| Exit policy | No exit variant turns the cohort positive; losses are dominated by friction and short-hold directional error. |
| Morning experiment readiness | All evidence gates FAIL (sessions/opportunities/fills floors). Earliest E1 satisfaction is months away; forward capture is healthy. |
| Symbol exclusions | Blocklist verified wired; evidence of benefit WEAK (small n) — kept as-is, not expanded. |
| Market vs EV-capped limit entry | Economically identical on all resolvable evidence (19/19 paired deltas $0). Order type is not a lever; friction ≈93% of the 1× loss must come from spread/fee/selection. |
| IV/RV credit spread experiment | GATE NOT MET: 1/40 settled trades. Infrastructure healthy; downstream builder gating limits throughput to ~0.05 opens/session (design tension flagged for a human decision; no mid-experiment tuning performed). |
| Stamped EV calibration | FAILED on the executable cohort: stamped theoretical_EV overstates realized outcome by ≈$311/trade with zero rank correlation. Do not use stamped EV for sizing, ranking, or promotion. |
| Validation bundle | All 5 tasks executed on one immutable export (2,224 input SHA-256s verified unchanged); every task independently reproduces the frozen phase numbers; manifest promotion = blocked. |
| Dashboard | Self-test PASS locally; server unit active, `/api/health` 200; read-only/fail-open architecture verified. |
| Test suite | 2,838 passed, 0 failed. |

## Code defects found and fixed during validation

- `oracle/ml/paired_execution.py`: the limit arm booked quote-touch fills at
  the cap price instead of the executable touched price, mechanically
  penalizing the limit arm. Fixed (fill = min(cap, executable)); regression
  test added.
- Earlier PR 3 module audit fixes are recorded in the branch history.

## What would change the verdict

Per the pre-registered floors: ≥60 verified forward sessions, ≥200 resolved
opportunities, ≥100 exactly reconciled fee-backed paper fills, positive
paired 95% lower bound, PF ≥ 1.3, Sharpe ≥ 1.0, and survival at 1.5×
friction. Simulated fills never count toward the fill floor. Any eligible
result still requires human review; no report can activate a trading rule.
