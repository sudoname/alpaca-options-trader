"""Paired split-level diagnostics. Never promotes or places orders."""
from pathlib import Path
import hashlib
import html
import json
from statistics import NormalDist
import numpy as np

ROOT = Path(__file__).parent
PLAN = json.loads((ROOT/"structural_registration.json").read_text(encoding="utf8"))


def audit(manifest, files):
    if not all(manifest.get(k) for k in ("source","availability","calendar","adjustments",
                                         "reviewer","untouched_from","sha256")):
        raise ValueError("BLOCKED provenance")
    if manifest["untouched_from"] > "2027-01-01" or not files or set(files)!=set(manifest["sha256"]):
        raise ValueError("BLOCKED scope")
    for name,path in files.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=manifest["sha256"][name]:
            raise ValueError("BLOCKED drift")


def partition(days):
    if list(days)!=sorted(set(days)) or any(d.year>2036 for d in days):
        raise ValueError("dates")
    return {k:[i for i,d in enumerate(days) if lo<=d.year<=hi]
            for k,lo,hi in [("train",1,2021),("validation",2022,2026),("holdout",2027,2036)]}


def evaluate(series, split):
    """Aligned per-period rows: net, benchmark, stressed net, stressed benchmark,
    turnover, exposure, independent completed observations (0 or 1).
    """
    if split not in ("train","validation","holdout") or set(series)!=set(PLAN["arms"]):
        raise ValueError("incomplete family")
    x = np.asarray(list(series.values()),dtype=float)
    if x.ndim!=3 or x.shape[2]!=7 or not np.isfinite(x).all() or np.any(x[:,:,:4]<=-1):
        raise ValueError("BLOCKED invalid returns")
    m,n,_ = x.shape
    b = PLAN["block"]
    if n < b:
        return {k:dict(verdict="UNDERPOWERED") for k in series}
    excess = x[:,:,0]-x[:,:,1]
    avg = excess.mean(axis=1)
    rng = np.random.default_rng(20261217)
    samples = np.empty((10000,m))
    for i in range(0,10000,50):
        starts = rng.integers(0,n,(50,(n+b-1)//b,1))
        idx = ((starts+np.arange(b))%n).reshape(50,-1)[:,:n]
        samples[i:i+50] = excess[:,idx].mean(axis=2).T
    p = (1+((samples-avg)>=avg).sum(axis=0))/10001
    order = p.argsort()
    holm = np.empty(m)
    holm[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(m,0,-1)))
    bound = np.quantile(samples,.05/m,axis=0)
    normal = NormalDist()
    scale = normal.inv_cdf(1-.05/m)+normal.inv_cdf(.8)
    result = {}
    for j,key in enumerate(series):
        net,bench,double,control,turn,exp,done = x[j].T
        wealth = np.r_[1,np.cumprod(1+net)]
        dd = float(max(1-wealth/np.maximum.accumulate(wealth)))
        loss = -net[net<0].sum()
        pf = float(net[net>0].sum()/loss) if loss else None
        se = samples[:,j].std()
        need = int(np.ceil(n*(scale*se*PLAN["periods"]/.03)**2))
        stress = (double-control).mean()
        status = "DESCRIPTIVE"
        if done.sum()<PLAN["minimum"] or n<need or se==0:
            status = "UNDERPOWERED"
        elif split=="holdout":
            passed = (net.mean()>0 and bound[j]>0 and holm[j]<.05 and stress>0
                      and dd<=.2 and pf is not None and pf>=1.25)
            status = "FORWARD REVIEW REQUIRED" if passed else "NOT SUPPORTED"
        result[key] = dict(verdict=status,completed=int(done.sum()),required_periods=need,
            expectancy=float(net.mean()),benchmark=float(bench.mean()),excess=float(avg[j]),
            annualized=float(wealth[-1]**(PLAN["periods"]/n)-1),profit_factor=pf,
            max_drawdown=dd,expected_shortfall=float(np.sort(net)[:max(1,int(.05*n))].mean()),
            turnover=float(turn.sum()),exposure=float(exp.mean()),double_excess=float(stress),
            lower=float(bound[j]),p=float(p[j]),holm=float(holm[j]),bonferroni=min(1.,float(m*p[j])))
    return result


def dashboard(report):
    keys = list(dict.fromkeys(k for row in report.values() for k in row))
    def line(values):
        return "<tr>"+"".join("<td>"+html.escape(str(v))+"</td>" for v in values)+"</tr>"
    return ("<!doctype html><meta charset=utf-8><title>Research</title>"
            "<h1>Research only</h1><table>"+line(["Arm"]+keys)+
            "".join(line([name]+[r.get(k,"") for k in keys]) for name,r in report.items())+"</table>")
