"""Paired session resampling, including zero-trade sessions."""
import random
import math

def paired_intervals(daily, sessions, models, n_boot=20000, seed=42, alpha=.05):
    days=sorted(sessions)
    challengers=[m for m in models if m!="control"]
    # Two friction scenarios are reported, so correct across both.
    tail=alpha/(2*2*len(challengers))
    result={}
    for model in challengers:
        delta=[daily[model].get(d,0)-daily["control"].get(d,0) for d in days]
        if len(days)<2:
            result[model]={"status":"insufficient_sessions","ci":None}
            continue
        rng=random.Random(seed)
        draws=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(n_boot))
        lo=draws[math.floor(tail*(n_boot-1))]
        hi=draws[math.ceil((1-tail)*(n_boot-1))]
        result[model]={"status":"estimated","mean_daily_delta":sum(delta)/len(delta),
                       "ci":[lo,hi],"sessions":len(days),"familywise_alpha":alpha,
                       "comparisons":2*len(challengers),"bootstrap_draws":n_boot}
    return result
