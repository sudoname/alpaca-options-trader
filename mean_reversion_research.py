"""Research-only closed-bar signals. No broker access or order submission."""
import math

def signals(high, low, close):
    """Chronological completed bars; return entry/exit flags for final bar."""
    if not (len(high) == len(low) == len(close)):
        raise ValueError("unaligned bars")
    if any(not math.isfinite(x) for series in (high, low, close) for x in series):
        raise ValueError("nonfinite bar")
    if any(not l <= c <= h for h,l,c in zip(high,low,close)):
        raise ValueError("invalid OHLC")
    n = len(close)
    out = dict(williams_entry=False, williams_exit=False, triple_entry=False, triple_exit=False)
    if n >= 2:
        hi, lo = max(high[-2:]), min(low[-2:])
        wr = -100*(hi-close[-1])/(hi-lo) if hi > lo else None
        out.update(williams_entry=wr is not None and wr < -90,
                   williams_exit=close[-1] > high[-2] or (wr is not None and wr > -30))
    if n >= 6:
        changes = [b-a for a,b in zip(close,close[1:])]
        g = sum(max(x,0) for x in changes[:5])/5
        l = sum(max(-x,0) for x in changes[:5])/5
        def rsi(g,l):
            return 100*g/(g+l) if g+l else 50.0
        rs = [rsi(g,l)]
        for x in changes[5:]:
            g,l = (4*g+max(x,0))/5,(4*l+max(-x,0))/5
            rs.append(rsi(g,l))
        out["triple_exit"] = rs[-1] > 50
        out["triple_entry"] = n >= 200 and rs[-1] < 30 and rs[-4] < 60 and all(a>b for a,b in zip(rs[-4:],rs[-3:])) and close[-1] > sum(close[-200:])/200
    return out
