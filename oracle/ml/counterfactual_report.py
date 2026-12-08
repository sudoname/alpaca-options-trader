"""Offline Oracle counterfactual report. No broker calls or trading changes."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
from .counterfactual_integrity import evaluate

def report(decisions, quotes, **kwargs):
    grouped = defaultdict(list)
    for q in quotes:
        grouped[q["contract"]].append(q)
    seen = set()
    results = []
    for d in decisions:
        identity = d["decision_id"]
        if identity in seen:
            raise ValueError("duplicate decision identity")
        seen.add(identity)
        r = evaluate(d, grouped[d["contract"]], **kwargs)
        results.append({"decision_id":identity, **r})
    resolved = [r for r in results if r["state"]=="quote_replayed"]
    complete = bool(results) and len(resolved)==len(results)
    reasons = defaultdict(int)
    for r in results:
        if r["state"] != "quote_replayed":
            reasons[r.get("reason","unknown")] += 1
    grades = sorted({r["evidence_grade"] for r in resolved})
    return {"evidence":"hypothetical quote replay only", "promotion":"blocked",
            "opportunities":len(results), "resolved":len(resolved),
            "unresolved":len(results)-len(resolved),
            "unresolved_reasons":dict(reasons),
            "evidence_grades":grades,
            "resolved_subset_net_usd":sum(r["net_usd"] for r in resolved),
            "full_net_usd":sum(r["net_usd"] for r in resolved) if complete else None,
            "results":results}

def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions",required=True)
    p.add_argument("--quotes",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--fee-per-side",required=True,type=float)
    p.add_argument("--slippage",required=True,type=float)
    p.add_argument("--horizon-seconds",required=True,type=int)
    p.add_argument("--allowed-provenance",default="opra",
                   help="Comma-separated quote provenance whitelist. Non-OPRA "
                        "feeds are labeled indicative_feed_replay in output.")
    a=p.parse_args()
    allowed=tuple(s.strip() for s in a.allowed_provenance.split(",") if s.strip())
    r=report(read_jsonl(a.decisions),read_jsonl(a.quotes),
             fee_per_side=a.fee_per_side,slippage=a.slippage,
             horizon_seconds=a.horizon_seconds,allowed_provenance=allowed)
    out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in r.items() if k!="results"}))

if __name__=="__main__":
    main()
