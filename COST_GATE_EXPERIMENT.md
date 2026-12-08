# Entry Cost Gate — Pre-Registered Cost-Reduction Experiment

Status: **REGISTERED 2026-12-08, FLAG OFF, UNTESTED.** Registered BEFORE the
gate was ever enabled. Applies to the smart-trader **paper** entry path only
(`ALPACA_PAPER=true`); nothing here promotes any strategy or weakens any
PR #3 gate — the no-trade champion verdict stands regardless of this
experiment's outcome.

## 1. Motivation (from frozen retrospective evidence, outcomes NOT re-used)

Phase 10 of the PR #3 validation froze two facts about the executable
cohort (19 round trips, window ≤ 2026-12-07):

- Round-trip friction — `(fill vs mid) × 100 × qty + fees` per leg, the
  `morning_exit_paths` convention — totals **$1,135.93 ≈ $59.79/fill**,
  ~93% of the 1× net loss.
- Order type is a non-lever: market vs EV-capped limit produced **$0.00**
  delta on all 19 pairs. The only remaining execution levers are *which*
  contracts are entered and *whether* to enter at all.

Hypothesis: blocking entries whose **decision-time quoted crossing cost**
is expensive reduces realized friction per trade without collapsing
throughput. This is a cost hypothesis, not an alpha hypothesis.

## 2. Threshold derivation (eligibility only — no outcome peeking)

Thresholds were sized from decision-time quotes ONLY. At no point were
spreads joined to trade P&L; no outcome column was read while choosing
them. Two populations:

Executed-cohort decision quotes (n=21, `execution_candidates.jsonl`):
relative spreads are all < 1% of mid (a 3–5% relative gate passes 21/21 —
non-binding), but premiums are high ($8.5–$19.9 mid), so the **dollar**
spread is what prices the friction: median $0.08, max $0.17.

| gate | pass (executed cohort, n=21) | pass (blocked-quote tape, n=37,183) |
|---|---|---|
| abs spread ≤ $0.05 | 4/21 (19%) | 5% |
| **abs spread ≤ $0.10** | **15/21 (71%)** | **17%** |
| abs spread ≤ $0.15 | 19/21 (90%) | 29% |
| rel spread ≤ 3% | 21/21 (100%) | 68% |

Chosen gate (registered now, before any gated trade exists):
- **`COST_GATE_MAX_ABS_SPREAD` = $0.10** — binds meaningfully (71%
  throughput on the cohort that actually traded) and caps the quoted
  round-trip crossing cost at ≤ $20/contract (full spread both ways),
  vs the $59.79/fill benchmark.
- **`COST_GATE_MAX_REL_SPREAD_PCT` = 3%** — a belt for low-premium
  contracts where $0.10 would be relatively enormous; non-binding on the
  historical cohort by construction.
- **`COST_GATE_MIN_TOP_SIZE` = 1** (liquidity tier, fail-open on missing
  size data unless `COST_GATE_REQUIRE_SIZE_DATA=1`): top-of-book
  bid/ask size must be ≥ 1 contract on both sides. Historical candidate
  extracts did not persist sizes, so this starts as a near-non-binding
  sanity tier; the shadow quote tape records sizes on 100% of rows, so a
  tightened tier would be a NEW registered amendment on fresh data.

## 3. Mechanics (flag `ENTRY_COST_GATE`, default OFF)

- Pure module `entry_cost_gate.py` (no broker access, no I/O):
  `evaluate_entry_cost_gate(quote, cfg)` returns `None` (pass) or a short
  reason token.
- Hook: `smart_trader.place_order_with_stops`, AFTER the stale-quote
  guard, on the same freshest quote used to price the entry. Fail-closed
  on a one-sided/invalid quote (`no_two_sided_quote`) — the crossing cost
  cannot be bounded without both sides.
- A block sets `last_block_reason = "cost_gate:<token>"` and returns
  `None`; the scheduler records it through the existing blocked-decision
  path (`mode="live-paper-blocked"`), so gated-away entries remain fully
  auditable and counterfactualable.
- Flag OFF (default): the function returns `None` immediately; entry
  behavior is byte-for-byte unchanged.

Env: `ENTRY_COST_GATE=0`, `COST_GATE_MAX_ABS_SPREAD=0.10`,
`COST_GATE_MAX_REL_SPREAD_PCT=3`, `COST_GATE_MIN_TOP_SIZE=1`,
`COST_GATE_REQUIRE_SIZE_DATA=0`.

## 4. Evidence gate (decided in advance)

Evaluated only after **n ≥ 40 gate-ON paper fills** (broker-confirmed
round trips with the flag enabled). The hypothesis is SUPPORTED only if
BOTH:

1. **Mean realized friction per fill < $40** (≥ 1/3 below the frozen
   $59.79 benchmark), computed with the exact Phase 10 convention on
   fee-backed fills; AND
2. **Block rate ≤ 60%** of otherwise-submittable entries over the same
   window (throughput preserved — a gate that blocks everything trivially
   "wins" on friction and is useless).

Reported but NOT gated on (sample will be far too small for significance):
mean net P&L per trade vs the pre-gate forward baseline. No claim of
improved expectancy is made or implied by a pass.

Failure rule: if the gate fails after 40–60 fills, record the conclusion
and turn the flag off — no threshold tuning on the same sample; any
revised thresholds require a fresh registration and fresh data.

## 5. What a pass does NOT establish

- Any positive expectancy (PR #3 verdict INSUFFICIENT_EVIDENCE stands).
- That quoted-spread friction equals realized friction (slippage beyond
  the quote and adverse selection remain measured, not assumed away).
- Anything about the blocked entries' counterfactual P&L — that analysis
  uses the recorded blocks and is reported descriptively only.
