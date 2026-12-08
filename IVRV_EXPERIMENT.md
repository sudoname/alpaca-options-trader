# IV-RV Credit-Spread Paper Experiment — Protocol & Evidence Gate

Status: **PAPER EXPERIMENT, UNTESTED**. Nothing here touches the live order
path. Every position is simulated by `spread_paper_trader.SpreadPaperTrader`
(no broker client, no order submission exists anywhere in the spread code).

## 1. Hypothesis (pre-registered before any results exist)

Defined-risk CREDIT spreads (bull put / bear call / iron condor), opened only
when ATM implied volatility is RICH versus trailing realized volatility
(IV/RV >= 1.25), have positive expected after-fee P&L per dollar of max loss —
paying the FULL quoted spread at entry and explicit per-leg fees.

Why this and not something else — the literature triangulates here:
- Goyal & Saretto (JFE 2009): the RV−IV cross-section predicts option
  returns; selling expensive vol is the documented premium.
- Bakshi & Kapadia (RFS 2003), Coval & Shumway (JF 2001): the variance risk
  premium makes long premium structurally negative-EV.
- Bryzgalova, Pavlova & Sikorskaya (JF 2023): retail losses concentrate in
  exactly what this bot currently does live (single-leg buys, short-dated);
  Beckmeyer, Branger & Gayda (0DTE): multi-leg premium-collecting trades are
  the profitable cell.
- Our own ledger: live single-leg mean net P&L ≈ −15%/trade, win rate 37.5%.

## 2. Mechanics (`iv_rv_experiment.py`, flag `ENABLE_IVRV_CREDIT_PAPER`, default OFF)

- **RV**: trailing annualized vol of log returns from 'all'-adjusted daily
  closes (window 252, min 60 obs) — same bar machinery as the session work.
- **IV**: ATM call snapshot IV on the nearest expiration — the same IV source
  `smart_trader.propose_spread` uses, so the gate and the structure agree.
- **Gate**: IV/RV >= `IVRV_MIN_RATIO` (1.25). This is the ONLY experiment
  filter (`IVRV_MIN_ORACLE_SCORE` defaults to 0 so the oracle score cannot
  confound the tested variable; it is still recorded for later analysis).
- **Structure**: whatever `propose_spread` builds, accepted ONLY if it is a
  credit strategy; debit structures are skipped and the skip is recorded.
- **Entry fills (conservative)**: SELL legs at BID, BUY legs at ASK — the
  simulation pays the full quoted spread. Muravyev & Pearson show real
  effective spreads are < 40% of quoted with timing, so this is a lower
  bound on realizable edge. If any crossed-side quote is missing, no trade.
- **Exit**: held to expiration; every leg settles at INTRINSIC value from the
  official raw daily close of the underlying on expiration day. No early
  management (a management overlay would be a separate, later hypothesis).
- **Fees**: set `IVRV_FEE_PER_CONTRACT_SIDE` to an observed or conservative
  dollar cost per contract leg per side. Two legs pay four fee sides at entry
  and expiration; four legs pay eight. Without this input or complete leg
  records the evidence summary says `INSUFFICIENT_COST_DATA` and cannot pass.
  The paper fill itself remains modeled, not a broker execution.
- **Recording**: one JSONL row per SCANNED symbol per run
  (`iv_rv_scan_ledger.jsonl`), opened or not, so evaluation runs over the
  full candidate set — no survivorship in the ledger. Positions/trades live
  in dedicated files (`iv_rv_paper_positions.json` / `iv_rv_paper_trades.json`),
  isolated from the legacy spread paper flow.

## 3. Evidence gate (decided in advance; `--status` computes it)

The hypothesis is SUPPORTED only when ALL of:
1. **n >= 40 settled trades** (not open MTM — settled at intrinsic only);
2. **mean after-fee P&L per $ max-loss > 0**, with every settled trade costed;
3. **t-stat >= 2** on that mean (se from the settled-trade sample).

Until then every number this experiment produces is labeled UNTESTED.
If the gate fails after ~40–60 settled trades, the conclusion is recorded and
the experiment stops — no threshold-tuning on the same sample (that would be
in-sample fitting; any revised rule needs a fresh sample).

What passing the gate does NOT establish:
- that live fills match the crossed-quote assumption (it is conservative at
  entry but assumes exact intrinsic settlement and zero early-assignment
  cost on American-style single names — pin/assignment risk is unmodeled);
- regime robustness (the sample will span only the collection window);
- capacity beyond 1-contract structures.

A pass therefore graduates the idea to a LIVE paper-account stage with real
Alpaca paper fills, not to real-money execution.

## 4. Operations

```
# scan (weekday mid-morning ET; after the open settles)
python iv_rv_experiment.py --scan
# settle (weekday after the close, >= 16:30 ET so the official close exists)
python iv_rv_experiment.py --settle
# evidence-gate summary
python iv_rv_experiment.py --status
```

Env (all optional; defaults shown):
`ENABLE_IVRV_CREDIT_PAPER=0`, `IVRV_MIN_RATIO=1.25`, `IVRV_RV_WINDOW=252`,
`IVRV_MIN_RV_OBS=60`, `IVRV_MAX_OPENS_PER_RUN=3`, `IVRV_MIN_ORACLE_SCORE=0`,
`IVRV_FEE_PER_CONTRACT_SIDE=<measured or conservative dollars>`,
`IVRV_UNIVERSE=SPY,QQQ,AAPL,MSFT,NVDA,AMZN,META,GOOGL,TSLA,AMD`
(liquid names with tight chains, per the execution literature).

Safety: flag OFF → `--scan`/`--settle` do nothing and write nothing; the
module is never imported by `run_alpaca_intraday.py` or any live path.

## 5. Amendment v2 (pre-registered 2026-12-08): experiment-owned builder

**Status: registered BEFORE activation; sample clock restarts at activation.**

### 5.1 Problem (throughput, not outcome)

After ~4 weeks live-flagged, only 1 trade settled against a 40-trade floor.
Root cause (diagnosed from the scan ledger, not from outcomes): after the
richness gate passes, v1 delegates structure choice to
`smart_trader.propose_spread`, which applies its OWN independent gate —
`classify_volatility` needs IV/HV ≥ 1.20 ("overpriced") AND
`select_spread_strategy(vol_state, trend)` must land on a credit cell. Most
rich-IV scans therefore end in `builder_no_trade` or a debit structure. At
this rate the n ≥ 40 floor lands ~3 years out. The owner selected option (a):
an experiment-owned credit-structure builder.

### 5.2 Change (flag `IVRV_OWN_BUILDER`, default OFF)

When ON and the symbol is IV-RICH, the experiment builds its own structure
instead of calling `propose_spread`:

- **Structure: ALWAYS an iron condor** on the nearest expiration — the same
  expiration whose ATM snapshot supplies the gate IV, so gate and structure
  agree. The condor is the canonical delta-neutral expression of "IV rich vs
  RV": it removes the trend dependence that throttled v1 and tests the
  registered hypothesis (short expensive vol) directly.
- **Strike geometry copied verbatim from the v1 builder's condor targets**
  (no new tuning): short put nearest to spot × (1 − `IVRV_SHORT_OTM_PCT`/100),
  short call nearest to spot × (1 + `IVRV_SHORT_OTM_PCT`/100) — default 3,
  matching `propose_spread`'s 0.97/1.03 — wings `IVRV_WING_WIDTH` (default
  5.0, matching `SPREAD_WING_WIDTH`) beyond the shorts, all snapped to
  available strikes.
- **Validation unchanged**: the structure is built by
  `spread_builder.build_iron_condor`, so every hard rejection still applies —
  undefined risk, missing quote, per-leg spread > `IVRV_MAX_LEG_SPREAD_PCT`
  (15%), max loss > `IVRV_MAX_LOSS` ($500), non-positive credit.
- **Everything downstream unchanged**: conservative crossed entry (SELL@BID /
  BUY@ASK), intrinsic settlement at expiry, per-leg fees, one ledger row per
  scanned symbol, max opens per run, duplicate-symbol rejection.

### 5.3 Sample clock restart (provenance, decided now)

- Every position/trade records `builder`: `"experiment_owned"` (v2) vs
  `"smart_trader"` (v1; absent on old rows ⇒ treated as v1).
- The evidence gate (unchanged: **n ≥ 40 settled costed trades, mean
  after-fee P&L per $ max-loss > 0, t ≥ 2**) is computed ONLY over
  `experiment_owned` trades once `IVRV_OWN_BUILDER` is on. v1 trades are
  permanently excluded from the gate and reported separately
  (`n_excluded_other_builder`).
- No v1 outcome was consulted in designing v2: the single settled v1 trade's
  P&L played no role; every v2 parameter is copied from pre-existing v1
  builder defaults. This amendment changes WHEN a structure is built, never
  how it is priced, filled, costed, or judged.
- Failure rule carries over: if the gate fails after ~40–60 settled v2
  trades, record the conclusion and stop — no threshold tuning on the sample.

Env added: `IVRV_OWN_BUILDER=0`, `IVRV_SHORT_OTM_PCT=3`,
`IVRV_WING_WIDTH=5.0`, `IVRV_MAX_LOSS=500`, `IVRV_MAX_LEG_SPREAD_PCT=15`.
