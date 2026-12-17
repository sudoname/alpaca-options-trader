"""Offline monthly SPY replay. No order client or network access."""
from dataclasses import dataclass
from datetime import datetime, date
from math import isfinite, log, sqrt
from statistics import stdev
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class Quote:
    symbol: str
    expiry: date
    right: str
    strike: float
    delta: float
    bid: float
    ask: float
    bidsize: int
    asksize: int
    timestamp: datetime
    available: datetime
    feed: str

    def valid(self, at):
        return (self.feed == "opra" and self.timestamp <= self.available <= at
                and (at-self.timestamp).total_seconds() <= 60
                and 0 < self.bid <= self.ask < float("inf")
                and min(self.bidsize,self.asksize) >= 1 and self.strike > 0
                and (self.right == "P" and -1 <= self.delta < 0 or
                     self.right == "C" and 0 < self.delta <= 1))


def select(arm, at, chain, spot):
    target = 45 if arm in (4,5) else 30
    delta = .15 if arm in (2,4,7) else .25
    eligible = [q for q in chain if q.valid(at) and
                abs((q.expiry-at.date()).days-target) <= 5]
    if not eligible:
        return ()
    expiry = min((q.expiry for q in eligible),
                 key=lambda d:(abs((d-at.date()).days-target),d))
    legs = []
    for right in ("PC" if arm == 7 else "P"):
        side = [q for q in eligible if q.expiry == expiry and q.right == right]
        if not side:
            return ()
        short = min(side,key=lambda q:(abs(q.strike-spot) if arm == 1 else
                                       abs(abs(q.delta)-delta),q.strike,q.symbol))
        legs.append((1,short))
        if arm != 1:
            wings = [q for q in side if q.strike == short.strike + (-5 if right=="P" else 5)]
            if len(wings) != 1:
                return ()
            legs.append((-1,wings[0]))
    if arm == 7 and legs[0][1].strike >= legs[2][1].strike:
        return ()
    return tuple(legs)


def premium(legs, stress=1):
    if stress not in (1,2):
        raise ValueError("cost scenario")
    return sum(sign*(q.ask+q.bid)/2-stress*((q.ask-q.bid)/2+.01)
               for sign,q in legs)*100 - len(legs)*.68*stress


def settlement(legs, spot):
    if not isfinite(spot) or spot <= 0:
        raise ValueError("settlement price")
    return 100*sum(sign*max(0,(q.strike-spot)*(1 if q.right=="P" else -1))
                   for sign,q in legs)


def assigned(legs, symbol, at, stock_bid, stock_ask, exits, stress=1):
    """Flatten one assigned short and close all remaining legs at executable quotes."""
    if not 0 < stock_bid <= stock_ask < float("inf"):
        raise ValueError("stock quote")
    short = next(q for sign,q in legs if sign==1 and q.symbol==symbol)
    if at.date() >= short.expiry or at < short.available:
        raise ValueError("assignment time")
    debit = short.strike-stock_bid if short.right=="P" else stock_ask-short.strike
    remaining = []
    for sign,q in legs:
        if q != short:
            mark = exits[q.symbol]
            if mark.symbol != q.symbol or not mark.valid(at):
                raise ValueError("unresolved assignment")
            remaining.append((-sign,mark))
    return 100*debit-premium(remaining,stress)


def replay(months, stress=1):
    """Ordered independent sleeves. Each record spans first session to next first session.
    expirations maps expiry to official SPY settlement. No future settlement in selection.
    """
    ledger = {a:[] for a in range(1,11)}
    nav = {a:1_000_000 if a==1 else 100_000 for a in ledger}
    positions = {}
    previous = None
    for m in months:
        if any(m[k].tzinfo is None for k in ("at","end","known_at")):
            raise ValueError("timezone required")
        at = m["at"].astimezone(ET)
        end = m["end"].astimezone(ET)
        if (previous is not None and at!=previous or at.hour!=10 or at.minute!=30
                or not m["first_session"] or end <= at or m["known_at"] > at):
            raise ValueError("calendar or availability")
        if (not 0 < m["spot"] < float("inf") or
                (end.year-at.year)*12+end.month-at.month != 1):
            raise ValueError("spot or missing cycle")
        previous = end
        for a in ledger:
            start = nav[a]
            pnl = start * (m["spy_return"] if a==9 else m["cash_return"])
            reason = "benchmark"
            cost = risk = payoff = 0
            if a <= 8:
                reason = "overlap" if a in positions else "missing legs"
                legs = () if a in positions else select(a,at,m["chain"],m["spot"])
                if a in (6,8) and legs:
                    closes = m["prior_closes"]
                    iv = m["iv30"]
                    if len(closes)!=21 or not 0 < iv < float("inf"):
                        raise ValueError("filter evidence")
                    rv = stdev(log(y/x) for x,y in zip(closes,closes[1:]))*sqrt(252)
                    if a==6 and rv>=iv:
                        legs,reason = (), "filter"
                if legs:
                    credit = premium(legs,stress)
                    collateral = legs[0][1].strike*100 if a==1 else 500
                    loss = collateral-credit
                    if not 0 < credit < collateral or collateral > start or (a!=1 and loss > .005*start):
                        reason = "risk or credit"
                    else:
                        positions[a] = (legs,credit,loss,at)
                        reason = "entry"
                        cost = len(legs)*.68*stress
                if a in positions:
                    legs,credit,risk,opened = positions[a]
                    expiry = legs[0][1].expiry
                    event = m.get("assignments",{}).get(a)
                    if event:
                        if not max(opened,at) <= event["at"] < end:
                            raise ValueError("assignment outside period")
                        payoff = assigned(legs,stress=stress,**event)
                    elif expiry < end.date():
                        payoff = settlement(legs,m["expirations"][expiry])
                    else:
                        payoff = None
                    if payoff is not None:
                        pnl += credit-payoff
                        del positions[a]
            if not isfinite(pnl) or start+pnl<=0:
                raise ValueError("invalid ledger")
            nav[a] += pnl
            ledger[a].append(dict(date=at.date().isoformat(),reason=reason,net=pnl,
                                  contracts=[q.symbol for _,q in legs] if a<=8 and risk else [],
                                  entry_credit=credit if reason=="entry" else None,
                                  nav=nav[a],fees=cost,risk=risk,debit=payoff,
                                  unresolved=a in positions))
    return ledger
