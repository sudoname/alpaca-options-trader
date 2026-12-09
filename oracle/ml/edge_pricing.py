"""Research-only option pricing benchmarks; prices are per share."""
import math

def _validate(s,k,t,sigma,r,q):
    if not all(math.isfinite(x) for x in (s,k,t,sigma,r,q)) or min(s,k)<=0 or t<0 or sigma<0:
        raise ValueError("invalid option inputs")

def black_scholes(s,k,t,sigma,r=0.,q=0.,put=False):
    _validate(s,k,t,sigma,r,q)
    sign=-1 if put else 1
    if t==0:
        return max(0.,sign*(s-k))
    a,b=s*math.exp(-q*t),k*math.exp(-r*t)
    if sigma==0:
        return max(0.,sign*(a-b))
    v=sigma*math.sqrt(t)
    d1=(math.log(s/k)+(r-q)*t)/v+v/2
    d2=d1-v
    cdf=lambda x: .5*math.erfc(-x/math.sqrt(2))
    return max(0.,sign*(a*cdf(sign*d1)-b*cdf(sign*d2)))

def crr(s,k,t,sigma,r=0.,q=0.,put=False,american=True,steps=200):
    _validate(s,k,t,sigma,r,q)
    if not isinstance(steps,int) or not 1<=steps<=2000:
        raise ValueError("invalid steps")
    sign=-1 if put else 1
    if t==0:
        return max(0.,sign*(s-k))
    dt=t/steps
    if sigma==0:
        times=range(steps+1) if american else (steps,)
        return max(math.exp(-r*i*dt)*max(0.,sign*(s*math.exp((r-q)*i*dt)-k)) for i in times)
    h=sigma*math.sqrt(dt)
    p=(math.expm1((r-q)*dt+h))/math.expm1(2*h)
    if not 0<=p<=1:
        raise ValueError("CRR no-arbitrage condition violated")
    discount=math.exp(-r*dt)
    values=[max(0.,sign*(s*math.exp((2*j-steps)*h)-k)) for j in range(steps+1)]
    for i in range(steps-1,-1,-1):
        for j in range(i+1):
            v=discount*((1-p)*values[j]+p*values[j+1])
            values[j]=max(v,sign*(s*math.exp((2*j-i)*h)-k)) if american else v
    return values[0]
