"""Offline paired replay of frozen model decisions; no broker dependencies.

Input JSONL: one row per candidate, with candidate_id, session, entry_ask,
exit_bid, and scores (model -> predicted exit bid per share). Missing scores
are abstentions. Quotes must be independently time-aligned before export.
This is a quote proxy, not a fill simulator or evidence of executable fills.
"""
import argparse
import json
import math
from collections import defaultdict

MODELS=("control","black_scholes","crr","neural_network","lightgbm","ensemble")

def replay(rows, fee=0.65, slippage=0.01, friction=1.0):
    if not all(math.isfinite(x) and x>=0 for x in (fee,slippage,friction)):
        raise ValueError("invalid costs")
    cost=2*friction*(fee+100*slippage)
    trades=defaultdict(list)
    seen=set()
    missing=defaultdict(int)
    rejected=defaultdict(int)
    daily=defaultdict(lambda: defaultdict(float))
    sessions=set()
    for row in rows:
        key=row["candidate_id"]
        if key in seen:
            raise ValueError("duplicate candidate")
        seen.add(key)
        sessions.add(row["session"])
        ask,bid=float(row["entry_ask"]),float(row["exit_bid"])
        if not all(math.isfinite(x) and x>=0 for x in (ask,bid)) or ask==0:
            raise ValueError("invalid quote")
        scores=row["scores"]
        for model in MODELS:
            score=scores.get(model)
            if score is None:
                missing[model]+=1
                continue
            score=float(score)
            if not math.isfinite(score) or score<0:
                raise ValueError("invalid forecast")
            if 100*(score-ask)>cost:
                pnl=100*(bid-ask)-cost
                trades[model].append(pnl)
                daily[model][row['session']]+=pnl
            else:
                rejected[model]+=1
    result={}
    for model in MODELS:
        pnl=trades[model]
        gains=sum(x for x in pnl if x>0)
        losses=-sum(x for x in pnl if x<0)
        result[model]={"trades":len(pnl),"abstentions":len(seen)-len(pnl),
                       "missing_score":missing[model],"below_threshold":rejected[model],
                       "net_pnl":sum(pnl),"expectancy":sum(pnl)/len(pnl) if pnl else None,
                       "profit_factor":gains/losses if losses else None,
                       "promotion_eligible":False}
    from oracle.ml.edge_statistics import paired_intervals
    return {"paired_vs_control":paired_intervals(daily, sessions, MODELS), "candidate_count":len(seen),"sessions":len(sessions),
            "provenance":"quote_proxy_unverified","friction":friction,"models":result}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--output",required=True)
    args=p.parse_args()
    with open(args.input) as f:
        rows=[json.loads(line) for line in f if line.strip()]
    result={"base":replay(rows),"stress":replay(rows,friction=1.5)}
    with open(args.output,"w") as f:
        json.dump(result,f,indent=2,allow_nan=False)

if __name__=="__main__":
    main()
