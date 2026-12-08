"""Monthly validation-bundle re-run with drift detection vs bundle_dec08.

Read-only research automation (no broker access, no order placement):

1. Assemble a fresh export directory = frozen base export (the dec07 input
   snapshot) overlaid with refreshed live files (ledger, activities CSV,
   orders CSV, quote ticks) listed in a refresh config. The ledger copy has
   its sqlite journal flipped WAL -> DELETE so the input set is immutable
   while tasks run.
2. Run the existing, unchanged ``oracle.ml.validation_bundle`` orchestrator
   against it with the PR #3 frozen parameters.
3. Extract headline aggregates from the new bundle and diff them against a
   committed baseline (deploy/revalidation_baseline_dec08.json).

This is DRIFT DETECTION ONLY. An alarm never promotes anything; a verdict
change requires human review through the registered promotion process.
The PR #3 verdict (INSUFFICIENT_EVIDENCE, promotion blocked) stands until
that process says otherwise.

Exit codes: 0 = ran clean, no alarms; 2 = alarms present (see drift report);
3 = could not run (missing base export / orchestrator failure).
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import date
from pathlib import Path

# Headline aggregates per bundle file. Dotted paths; missing -> None.
# Chosen to detect pipeline/world drift without copying raw evidence rows.
KEY_PATHS = {
    "manifest.json": [
        "input_unchanged",
        "promotion",
        "tasks.broker_truth.status",
        "tasks.gbm.status",
        "tasks.execution.status",
        "tasks.morning.status",
        "tasks.counterfactual.status",
    ],
    "broker_truth.json": [
        "sum_after_order_fees",
        "unallocated_account_fees",
        "counts.fill_backed_fee_unknown",
    ],
    "gbm/profitability_verdict.json": [
        "status",
        "promotion.verdict",
        "gbm.net_pnl_1x",
        "gbm.net_pnl_1_5x",
        "sessions",
        "eligible_opportunities",
    ],
    "execution.json": [
        "status",
        "n_candidates",
        "n_paired_resolved",
        "market_pnl_on_paired",
        "limit_pnl_on_paired",
    ],
    "counterfactual.json": [
        "promotion",
        "opportunities",
        "resolved",
        "resolved_subset_net_usd",
    ],
}

FROZEN_PARAMS = {  # PR #3 bundle invocation, frozen
    "fee_per_side": 0.65,
    "slippage": 0.01,
    "horizon_seconds": 1800,
    "allowed_provenance": "indicative_latest",
}


def _get_path(obj, dotted):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def extract_summary(bundle_dir):
    """{relative file -> {dotted path -> value|None}} for KEY_PATHS."""
    bundle_dir = Path(bundle_dir)
    summary = {}
    for rel, paths in KEY_PATHS.items():
        p = bundle_dir / rel
        data = None
        if p.is_file():
            try:
                data = json.loads(p.read_text())
            except (OSError, json.JSONDecodeError):
                data = None
        summary[rel] = {dp: _get_path(data, dp) if isinstance(data, dict)
                        else None for dp in paths}
    return summary


def _values_differ(a, b, atol):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) > atol
    return a != b


def compare_to_baseline(current, baseline, atol=0.01):
    """Diff two extract_summary() shapes.

    Returns {"changed": [...], "alarms": [...]}. Alarms (require human
    review; NEVER auto-promote):
      - promotion_not_blocked: any promotion field != "blocked"
      - task_not_executed / input_changed: pipeline integrity failures
      - verdict_drift: GBM promotion verdict differs from baseline
    Numeric drift alone is recorded in "changed" but does not alarm —
    live evidence files are EXPECTED to grow month over month.
    """
    changed, alarms = [], []
    for rel, paths in KEY_PATHS.items():
        for dp in paths:
            cur = (current.get(rel) or {}).get(dp)
            base = (baseline.get(rel) or {}).get(dp)
            if _values_differ(cur, base, atol):
                changed.append({"file": rel, "key": dp,
                                "baseline": base, "current": cur})

    man = current.get("manifest.json") or {}
    if man.get("input_unchanged") is not True:
        alarms.append("input_changed")
    for dp in KEY_PATHS["manifest.json"]:
        if dp.startswith("tasks.") and man.get(dp) != "executed":
            alarms.append(f"task_not_executed:{dp.split('.')[1]}")
    for rel, dp in (("manifest.json", "promotion"),
                    ("counterfactual.json", "promotion")):
        if (current.get(rel) or {}).get(dp) != "blocked":
            alarms.append(f"promotion_not_blocked:{rel}")
    cur_verdict = (current.get("gbm/profitability_verdict.json") or {}) \
        .get("promotion.verdict")
    base_verdict = (baseline.get("gbm/profitability_verdict.json") or {}) \
        .get("promotion.verdict")
    if cur_verdict != base_verdict:
        alarms.append(f"verdict_drift:{base_verdict}->{cur_verdict}")

    return {"changed": changed, "alarms": alarms}


def _flip_journal_delete(db_path):
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA journal_mode=DELETE")
        con.commit()
    finally:
        con.close()


def assemble_export(base_export, refresh_map, export_dir):
    """Copy the frozen base export, then overlay refreshed live files.

    refresh_map: {relative export name -> absolute source path}. A source
    pointing at a directory replaces the whole subtree. A missing source is
    recorded (the orchestrator will mark dependent tasks blocked, which the
    comparison flags as task_not_executed). Any copied *.db has its sqlite
    journal flipped to DELETE so the input hash set stays immutable.
    """
    export_dir = Path(export_dir)
    if export_dir.exists():
        raise ValueError(f"export dir already exists: {export_dir}")
    shutil.copytree(base_export, export_dir)
    missing = []
    for rel, src in sorted((refresh_map or {}).items()):
        src = Path(src)
        dst = export_dir / rel
        if not src.exists():
            missing.append(rel)
            continue
        if src.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    for db in export_dir.rglob("*.db"):
        _flip_journal_delete(db)
    return {"refreshed": sorted(set(refresh_map or {}) - set(missing)),
            "missing_sources": missing}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-export", required=True,
                    help="frozen dec07 input snapshot directory")
    ap.add_argument("--refresh", required=True,
                    help="JSON config: relative export name -> live source path")
    ap.add_argument("--baseline", required=True,
                    help="committed baseline summary (dec08)")
    ap.add_argument("--workdir", required=True,
                    help="parent dir for dated export/bundle/drift outputs")
    ap.add_argument("--stamp", default=None,
                    help="override date stamp (default: today, YYYYMMDD)")
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--keep-export", action="store_true",
                    help="keep the assembled export dir after the run "
                         "(default: delete it — it is a ~1.7G disposable "
                         "copy; kept automatically on orchestrator failure)")
    a = ap.parse_args(argv)

    stamp = a.stamp or date.today().strftime("%Y%m%d")
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    export_dir = work / f"export_{stamp}"
    bundle_dir = work / f"bundle_{stamp}"
    drift_path = work / f"drift_{stamp}.json"

    if not Path(a.base_export).is_dir():
        print(json.dumps({"error": f"base export missing: {a.base_export}"}))
        return 3
    refresh_map = json.loads(Path(a.refresh).read_text())
    baseline = json.loads(Path(a.baseline).read_text())

    assembly = assemble_export(a.base_export, refresh_map, export_dir)

    from oracle.ml import validation_bundle
    try:
        validation_bundle.run(
            str(export_dir), str(bundle_dir),
            FROZEN_PARAMS["fee_per_side"], FROZEN_PARAMS["slippage"],
            FROZEN_PARAMS["horizon_seconds"],
            allowed_provenance=FROZEN_PARAMS["allowed_provenance"],
            timeout_seconds=a.timeout_seconds)
    except Exception as e:
        # Export dir intentionally kept for debugging the failure.
        print(json.dumps({"error": f"orchestrator failed: {e}"}))
        return 3

    if not a.keep_export:
        shutil.rmtree(export_dir, ignore_errors=True)

    summary = extract_summary(bundle_dir)
    diff = compare_to_baseline(summary, baseline)
    report = {
        "stamp": stamp,
        "frozen_params": FROZEN_PARAMS,
        "assembly": assembly,
        "summary": summary,
        "baseline_file": str(a.baseline),
        "changed": diff["changed"],
        "alarms": diff["alarms"],
        "note": ("Drift detection only. Alarms require human review; nothing "
                 "here promotes a strategy. PR #3 verdict stands."),
    }
    drift_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"stamp": stamp, "alarms": diff["alarms"],
                      "n_changed": len(diff["changed"]),
                      "drift_report": str(drift_path)}))
    return 2 if diff["alarms"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
