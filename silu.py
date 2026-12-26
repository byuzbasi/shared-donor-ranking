"""Elementary rational SiLU derivative bounds used by the fourth-degree remainder."""
from fractions import Fraction as F
from math import factorial

def proof(params):
    h=F(params["step"])
    n=params["series"]
    end=params["until"]
    assert (h,n,end)==(F(1,64),12,12)
    # e^h lies between these endpoints by a geometric tail.
    lo=sum(h**k/factorial(k) for k in range(n+1))
    hi=lo+h**(n+1)/factorial(n+1)/(1-h/(n+2))
    grid=10**24
    down=lambda x:F((x.numerator*grid)//x.denominator,grid)
    up=lambda x:-down(-x)
    a=b=F(1)
    def times(x,y):
        return min(p*q for p in x for q in y),max(p*q for p in x for q in y)
    def add(x,y):return (x[0]+y[0],x[1]+y[1])
    def mul(c,x):return times((c,c),x)
    def sub(c,x):return (1-c*x[1],1-c*x[0])
    peaks=[F(0),F(0)]
    for i in range(int(end/h)):
        z=(h*i,h*(i+1))
        b=up(b*hi)
        sig=(a/(1+a),b/(1+b))
        v=(down(sig[1]*(1-sig[1])),up(sig[0]*(1-sig[0])))
        d=sub(2,sig)
        t=times(v,d)
        g=times(v,sub(6,v))
        derivatives=[add(mul(3,t),times(z,g)),add(mul(4,g),times(z,times(t,sub(12,v))))]
        for j,p in enumerate(derivatives):
            peaks[j]=max(peaks[j],abs(p[0]),abs(p[1]))
        a=down(a*lo)
    # Beyond 12 use sigmoid' <= exp(-x) and |1-12v|<=2.
    limits=[F(params[k]) for k in ("silu3","silu4")]
    assert limits==[F(1,3),F(9,16)]
    assert all(max(p,t/a)<c for p,t,c in zip(peaks,[3+end,4+2*end],limits,strict=True))
    return dict(cells=int(end/h),maxima=[str(p) for p in peaks],exp_lower=str(a))
