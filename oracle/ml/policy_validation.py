"""Evaluate pre-registered matched policy outcomes; never activates trading."""
import math
import random
from collections import defaultdict

def _quantile(sorted_vals, q):
    """Linear-interpolated empirical quantile of a pre-sorted list."""
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)

def compare(rows, sessions, *, draws=2000, seed=42):
    """Rows: decision_id, session, baseline, challenger, baseline_stress,
    challenger_stress (net USD or None). Sessions map date to verified bool.
    Abstentions must be explicit zero; unknown outcomes must be None.
    """
    if draws < 1 or not sessions:
        raise ValueError("nonempty calendar and positive draws required")
    daily = {d:[0.0]*4 for d in sessions}
    seen=set()
    unresolved=0
    keys=("baseline","challenger","baseline_stress","challenger_stress")
    for r in rows:
        if r["decision_id"] in seen or r["session"] not in daily:
            raise ValueError("duplicate decision or missing session")
        seen.add(r["decision_id"])
        vals=[r[k] for k in keys]
        if any(v is None for v in vals):
            unresolved+=1
            continue
        if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in vals):
            raise ValueError("invalid outcome")
        for i,v in enumerate(vals):
            daily[r["session"]][i]+=v
    complete=all(v is True for v in sessions.values()) and unresolved==0 and bool(seen)
    result={"sessions":len(sessions),"opportunities":len(seen),"unresolved":unresolved,
            "unverified_sessions":sum(v is not True for v in sessions.values()),
            "promotion":"blocked","status":"complete_research" if complete else "insufficient_evidence"}
    if not complete:
        return result
    days=[daily[d] for d in sorted(daily)]
    totals=[sum(d[i] for d in days) for i in range(4)]
    deltas=[d[1]-d[0] for d in days]
    rng=random.Random(seed)
    boot=sorted(sum(rng.choices(deltas,k=len(days)))/len(days) for _ in range(draws))
    result.update(dict(zip(keys,totals)), paired_mean=sum(deltas)/len(days),
                  paired_lower_95=_quantile(boot, .025),
                  paired_upper_95=_quantile(boot, .975),
                  positive_stressed=totals[3]>0,
                  evidence="matched research outcomes; not promotion evidence")
    return result
