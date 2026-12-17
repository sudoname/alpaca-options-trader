# Structural risk premia research program
Status: proposed protocol; no scoring or promotion authorized until registered and frozen.
Preserve all existing forward cohorts, models, results and private broker configuration. No live orders. No modification to existing strategy execution.
Before scoring: inventory data coverage, freeze code/config/data hashes, chronological train/validation/untouched holdout boundaries, cost assumptions and primary hypotheses. Previously inspected periods are not fresh holdout. Missing data blocks claims; never silently substitute.
Primary endpoint: net excess return on allocated capital versus matched benchmark. Report expectancy, PF, turnover, drawdown, expected shortfall, exposure, annualized returns and confidence intervals. Use time-block bootstrap preserving cross-arm dependence, Holm correction across primary comparisons, and predeclared power/sample floors. Proposed promotion gates: positive holdout expectancy, PF >=1.25, adjusted lower confidence bound above zero, positive net expectancy at double costs, predeclared drawdown limit, independent forward paper validation. Freeze strategy-specific thresholds before scoring; insufficient observations => underpowered. No optimization on holdout.
Implementation checklist: provenance and availability timestamps; deterministic replay; conservative fills; independent ledgers; risk limits; reproducible reports; unit/integration/no-lookahead/regression tests; dashboard with explicit blocked/underpowered statuses. No deployment as part of this PR.

## VRP protocol proposal
Hypothesis: short volatility earns compensation for bearing downside risk; defined-risk retail implementations may not capture it net of costs.
Universe SPY only initially. Monthly entry on first trading session, 10:30 ET; select nearest eligible expiry to target DTE (30 or 45, within 5 calendar days); deterministic tie break earlier expiry then strike. Short put nearest absolute target delta, long put $5 lower; skip if either leg unavailable. Hold to expiration with explicit assignment/exercise and settlement accounting, or close before expiration under separately frozen rule. No overlapping entries within an arm; report skipped months. Proposed arms:
1 ATM cash-secured 30 DTE put benchmark.
2 30 DTE 15 delta spread.
3 30 DTE 25 delta spread.
4 45 DTE 15 delta spread.
5 45 DTE 25 delta spread.
6 arm 3 filtered by trailing 20-session realized volatility below contemporaneous 30-day implied volatility (annualized).
7 30 DTE iron condor, 15 delta short put/call and $5 wings.
8 unfiltered matched arm 3 control on common eligible dates; report full-calendar comparison separately.
9 SPY total return benchmark.
10 cash/Treasury benchmark.
Freeze exact expiry/assignment, filter and sizing rules after data feasibility review and before registration/scoring. Capture full chains covering 25–50 DTE, timestamped bid/ask, sizes, Greeks and underlying, contract metadata, source/feed and availability timestamps. Reject stale/crossed quotes; no synthetic premiums or underlying-return substitution. Base fills sell bid/buy ask, close at opposite sides; midpoint sensitivity only, no assumed limit fills. Include commissions, fees, assignment, collateral and cash interest. Model multi-leg execution and legging risk. Size by maximum loss, proposed 0.5% NAV per entry and 2% aggregate open max loss, skip if one contract exceeds cap. Cash-secured benchmark separately capitalized. Stress crash gaps, volatility spikes, liquidity loss and early assignment. No claims of crash survivability without appropriate historical coverage; synthetic stress labeled separately.
Data gate: audit historical executable quotes and contemporaneous Greeks before choosing chronological splits. Proposed minimum 60 independent monthly holdout observations plus power analysis; if unavailable, report underpowered and collect forward paper observations. Do not manufacture history. Implement collector read-only with separate storage and no changes to active cohorts. Freeze registry before any backtest.
