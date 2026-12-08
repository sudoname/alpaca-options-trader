# Selection Breadth — Pre-Registered Concentration Constraint

Status: **REGISTERED 2026-12-08, FLAG OFF, UNTESTED.** Registered BEFORE the
constraint was ever enabled. Applies to the scheduler **paper** entry path
only (`ALPACA_PAPER=true`); nothing here promotes any strategy or weakens
any PR #3 gate — the no-trade champion verdict stands regardless of this
experiment's outcome.

## 1. Motivation (decision-time facts only; outcomes NOT consulted)

The executable decision cohort (`execution_candidates.jsonl`, n=21 entry
candidates over 6 sessions, window ≤ 2026-12-07) is heavily concentrated:

- **MSFT is 8/21 (38%)** of all entry candidates (and repeated 3× on single
  days: 2026-12-01 and 2026-12-03); QQQ repeated 3× on 2026-12-07.
- **100% of candidates are PUTS** (21/21) — `determine_option_strategy`
  defaults to calls but, in this regime, every entered setup was bearish.
- Existing guards do not bind on this: `MAX_POSITIONS_PER_UNDERLYING=1`
  only limits *concurrent* open positions (re-entry after a close is free),
  and no code anywhere counts or limits by option side.

Hypothesis: a per-symbol rolling cap plus a side-balance cap reduces
single-name and single-side concentration risk without collapsing
throughput. This is a **risk-shaping (diversification) hypothesis, not an
alpha hypothesis** — no claim of improved expectancy is made.

## 2. Threshold derivation (eligibility replay only — no outcome peeking)

The 21-candidate stream was replayed chronologically under rule variants,
counting only which candidates WOULD have been allowed (an allowed entry
joins the trailing history; the next candidate is checked against it). At
no point was any P&L or outcome column read.

| max/symbol per 7d | side cap | min sample | pass | blocked (symbol / side) |
|---|---|---|---|---|
| 1 | — | — | 10/21 (47%) | 11 / 0 |
| 2 | 0.75 | 8 | 10/21 (47%) | 6 / 5 |
| **2** | **0.75** | **10** | **12/21 (57%)** | **7 / 2** |
| 2 | — | — | 14/21 (66%) | 7 / 0 |
| 3 | 0.75 | 10 | 12/21 (57%) | 5 / 4 |

Chosen defaults (registered now, before any gated entry exists):

- **`BREADTH_WINDOW_DAYS` = 7** (calendar) — spans the same-week re-entry
  pattern that produced the MSFT run without reaching back a full month.
- **`BREADTH_MAX_PER_SYMBOL` = 2** per window — kills the 3-per-day
  repeats and the 8-in-a-week run while still allowing a name to re-enter
  once. Post-filter replay concentration: **max symbol share 38% → 25%**
  (MSFT 8 → 2).
- **`BREADTH_MAX_SIDE_FRACTION` = 0.75** with **`BREADTH_SIDE_MIN_SAMPLE`
  = 10** — the side tier stays silent until the trailing window holds 10
  entries, then blocks a candidate whose side would exceed 75% of the
  window (prospective count: `(same+1)/(n+1)`). On the replay this binds
  exactly twice — a belt against the 100%-put monoculture, not a quota
  that forces trades the signal engine never proposed.

Combined retrospective throughput: **12/21 (57%)**, block rate 43%.

## 3. Mechanics (flag `SELECTION_BREADTH`, default OFF)

- Pure module `selection_breadth.py` (no broker access, no I/O):
  `evaluate_selection_breadth(symbol, side, today, recent_entries, cfg)`
  returns `None` (pass) or a short reason token.
- Hook: `run_alpaca_intraday.IntradayScheduler._rank_and_enter`, inside the
  ranked entry loop, AFTER the daily-cap check and BEFORE
  `_enter_candidate`. A block logs `[BREADTH] <sym> blocked: <token>` and
  skips the candidate; lower-ranked candidates are still considered, so the
  daily cap can fill with different names/sides.
- State: `breadth_entries.json` (repo root, uncommitted), maintained by the
  scheduler ONLY when the flag is ON: every entry decision (armed order
  placed, or dry-run WOULD ENTER) appends `{day, symbol, side}`; every
  breadth block appends to a parallel `blocks` list so the §4 block rate is
  computed from recorded data, not reconstructed. Rows older than
  4× the window are pruned on save. Flag OFF: the file is never read,
  written, or created.
- Flag OFF (default): the evaluate function returns `None` immediately and
  the scheduler skips the hook — ranking/entry behavior is byte-for-byte
  unchanged.

Env: `SELECTION_BREADTH=0`, `BREADTH_WINDOW_DAYS=7`,
`BREADTH_MAX_PER_SYMBOL=2`, `BREADTH_MAX_SIDE_FRACTION=0.75`,
`BREADTH_SIDE_MIN_SAMPLE=10` (0 disables the side tier;
`BREADTH_MAX_PER_SYMBOL=0` disables the symbol tier).

## 4. Evidence check (decided in advance; descriptive, not a promotion gate)

Evaluated after **n ≥ 40 flag-ON entry decisions** (entries + breadth
blocks, from `breadth_entries.json`). The constraint is WORKING AS
REGISTERED only if ALL of:

1. **Max single-symbol share ≤ 30%** of flag-ON entries over the window
   (the mechanical target, with slack for small-sample lumpiness);
2. **Max single-side share ≤ 80%** of flag-ON entries once ≥ 20 exist;
3. **Block rate ≤ 50%** of otherwise-submittable entries (throughput
   preserved — a constraint that blocks most entries is a different,
   unregistered strategy).

Reported but NOT gated on: per-trade P&L of entered vs breadth-blocked
candidates (counterfactuals via the existing blocked-decision records).
No expectancy claim follows from a pass.

Failure rule: if any check fails after 40–60 decisions, record the
conclusion and turn the flag off — no threshold tuning on the same sample;
revised thresholds require a fresh registration and fresh data.

## 5. What a pass does NOT establish

- Any positive expectancy (PR #3 verdict INSUFFICIENT_EVIDENCE stands).
- That diversification across these names reduces realized portfolio
  variance (correlated mega-caps may move together anyway).
- Anything about blocked entries' counterfactual P&L — reported
  descriptively only.
