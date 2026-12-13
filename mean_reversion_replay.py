"""Offline research replay; underlying-price proxy, not broker fills."""
from dataclasses import dataclass
from math import isfinite
from mean_reversion_research import signals

@dataclass(frozen=True)
class Bar:
    timestamp: str
    open: float
    high: float
    low: float
    close: float

def replay(bars, strategy, bps=5, fee=1, notional=5000):
    if strategy not in ("williams", "triple", "combined"):
        raise ValueError("unknown strategy")
    if not all(isfinite(x) and x >= 0 for x in (bps,fee,notional)) or notional == 0 or bps >= 10000:
        raise ValueError("invalid costs or capital")
    if any(a.timestamp >= b.timestamp for a,b in zip(bars,bars[1:])):
        raise ValueError("timestamps must be strictly increasing")
    for b in bars:
        if not all(isfinite(x) and x > 0 for x in (b.open,b.high,b.low,b.close)) or not b.low <= min(b.open,b.close) <= max(b.open,b.close) <= b.high:
            raise ValueError("invalid OHLC")
    high,low,close=[],[],[]
    trades=[]
    position=None
    pending=None
    equity=peak=notional
    drawdown=0.0
    exposure=0
    rate=bps/10000
    for b in bars:
        if pending == "entry" and position is None:
            price=b.open*(1+rate)
            position=(b.timestamp,price,notional/price)
        elif pending == "exit" and position is not None:
            ts,price,qty=position
            net=qty*(b.open*(1-rate)-price)-2*fee
            trades.append(dict(entry=ts,exit=b.timestamp,net=net))
            equity+=net
            position=None
        pending=None
        high.append(b.high); low.append(b.low); close.append(b.close)
        s=signals(high,low,close)
        entry=s[strategy+"_entry"] if strategy!="combined" else s["williams_entry"] and s["triple_entry"]
        exit_=s[strategy+"_exit"] if strategy!="combined" else s["williams_exit"] or s["triple_exit"]
        if position is None and entry:
            pending="entry"
        elif position is not None and exit_:
            pending="exit"
        marked=equity
        if position is not None:
            exposure+=1
            _,price,qty=position
            marked+=qty*(b.close*(1-rate)-price)-2*fee
        peak=max(peak,marked)
        drawdown=max(drawdown,(peak-marked)/peak)
    wins=sum(t["net"] for t in trades if t["net"]>0)
    losses=-sum(t["net"] for t in trades if t["net"]<0)
    return dict(strategy=strategy,trades=trades,net=sum(t["net"] for t in trades),
                profit_factor=wins/losses if losses else None,
                win_rate=sum(t["net"]>0 for t in trades)/len(trades) if trades else None,
                max_drawdown=drawdown,exposure_bars=exposure,open_position=position,
                pending_signal=pending,promotion="BLOCK",evidence="underlying_proxy")

def compare(bars):
    return [replay(bars,s,bps=c,fee=0 if c==0 else 1)
            for s in ("williams","triple","combined") for c in (0,5,10)]
