"""Read-only research orchestration. Run from Oracle repository root."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def run(export, out, fee, slippage, horizon, allowed_provenance="opra",
        timeout_seconds=1800):
    export=Path(export).resolve()
    out=Path(out).resolve()
    if out==export or export in out.parents or out in export.parents:
        raise ValueError("use separate immutable input and output directories")
    out.mkdir(parents=True,exist_ok=False)
    specs=[
      ("broker_truth","oracle.ml.broker_truth",["--ledger","research_ledger.db","--activities","account_activities.csv"],["--out",str(out/"broker_truth.json")]),
      ("gbm","oracle.ml.profitability_research",["--dataset","dataset_bt1121.sqlite","--execution-calibration","execution_calibration.json"],["--out-dir",str(out/"gbm")]),
      ("execution","oracle.ml.paired_execution",["--candidates","candidates.jsonl","--quotes-dir","option_quotes"],["--out",str(out/"execution.json")]),
      ("morning","oracle.ml.morning_exits",["--ledger","research_ledger.db","--quotes-dir","quote_ticks","--calendar","sessions.json","--dataset","dataset.sqlite","--paper-orders","orders_all.csv","--paper-activities","account_activities.csv"],["--out",str(out/"morning.json")]),
      ("counterfactual","oracle.ml.counterfactual_report",["--decisions","blocked_decisions.jsonl","--quotes","blocked_quotes.jsonl"],["--out",str(out/"counterfactual.json"),"--fee-per-side",str(fee),"--slippage",str(slippage),"--horizon-seconds",str(horizon),"--allowed-provenance",str(allowed_provenance)])
    ]
    files=sorted(p for p in export.rglob("*") if p.is_file())
    before={str(p.relative_to(export)):digest(p) for p in files}
    statuses={}
    for name,module,inputs,extra in specs:
        missing=[v for v in inputs[1::2] if not (export/v).exists()]
        if missing:
            statuses[name]={"status":"blocked","missing":missing}
            continue
        args=[]
        for k,v in zip(inputs[::2],inputs[1::2]):
            args.extend([k,str(export/v)])
        with (out/(name+".log")).open("w") as log:
            try:
                p=subprocess.run([sys.executable,"-m",module,*args,*extra],stdout=log,stderr=subprocess.STDOUT,check=False,timeout=timeout_seconds)
                statuses[name]={"status":"executed" if p.returncode==0 else "failed_or_insufficient","returncode":p.returncode}
            except subprocess.TimeoutExpired:
                statuses[name]={"status":"timeout","timeout_seconds":timeout_seconds}
    after={str(p.relative_to(export)):digest(p) for p in sorted(export.rglob("*")) if p.is_file()}
    result={"input_unchanged":before==after,"input_sha256":before,"tasks":statuses,
            "promotion":"blocked","note":"Executed means command returned zero, not profitable or eligible. Inspect private reports."}
    (out/"manifest.json").write_text(json.dumps(result,indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--fee-per-side",required=True,type=float)
    p.add_argument("--slippage",required=True,type=float)
    p.add_argument("--horizon-seconds",required=True,type=int)
    p.add_argument("--allowed-provenance",default="opra")
    p.add_argument("--timeout-seconds",default=1800,type=int)
    a=p.parse_args()
    r=run(a.export,a.out,a.fee_per_side,a.slippage,a.horizon_seconds,
          allowed_provenance=a.allowed_provenance,timeout_seconds=a.timeout_seconds)
    print(json.dumps({"tasks":r["tasks"],"input_unchanged":r["input_unchanged"],"promotion":"blocked"}))
    return 0 if r["input_unchanged"] and all(t["status"]=="executed" for t in r["tasks"].values()) else 2

if __name__=="__main__":
    raise SystemExit(main())
