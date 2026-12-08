# Oracle PR 3: profitability validation and counterfactual integrity

Research only. No DT changes, no trading activation. Preserve frozen morning experiment and existing gates.

- Integrate fixed-horizon quote replay with blocked decision exports; retain legacy marks as diagnostic only. No underlying fallback in option profitability aggregates. Require exact contract, timestamp, quote provenance and depth. Validate fees and multiplier against contract/account evidence; current evaluator assumes standard 100 multiplier and illustrative costs.
- Run broker_truth, profitability_research, paired_execution and morning_exits per docs/profitability_validation.md on immutable server exports. Report exact fees, unmatched quantities and unresolved outcomes.
- Preregister matched comparisons of old/new exit settings and symbol exclusion, on fresh prospective data; report absolute and paired after-cost expectancy and uncertainty. Do not tune the frozen morning cohort.
- Run IV/RV status and verify collection, fee assumptions and settled-trade floor. Compare neural model incremental net profitability with frozen baseline.
- Update Oracle dashboard with evidence quality and privacy safeguards; update README. Run full pytest and CI; verify server capture in observation mode. Do not claim profitability from simulated fills or deploy new order-producing rules without approval.

Current evaluator is an initial standalone fixed-horizon research component, not yet integrated with scheduler or ledger. Server exports and forward evidence are required for results.

**Status (2026-12-08):** executed end-to-end on immutable server exports.
Aggregate outcomes in [pr3_validation_results.md](pr3_validation_results.md);
verdict INSUFFICIENT_EVIDENCE, promotion blocked, abstain policy upheld.
