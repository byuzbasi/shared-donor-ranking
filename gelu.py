"""Rational enclosure of the first four derivatives of the tanh GELU.
Positive half line by compact interval subdivision followed by an analytic tail.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial

def series_atan(q):
    # Alternating bounds with 12 and 13 terms at 1/q.
    low=sum(F((-1)**k,(2*k+1)*q**(2*k+1)) for k in range(12))
    return low,low+F(1,25*q**25)

def prove(cfg):
    spec=cfg["tanh_proof"]
    step,end=F(spec["start_step"]),spec["end"]
    n,m,grid=spec["series"],spec["halvings"],10**spec["decimals"]
    b=F(spec["coefficient"])
    assert b==F(44715,1000000) and (step,end,n,m)==(F(1,64),12,12,10)
    targets=tuple(map(F,cfg["gelu_bounds"]))
    assert targets==(F(23,20),F(4,5),F(4,5),F(8,5))
    a,z=series_atan(5)
    c,d=series_atan(239)
    pi=(16*a-4*d,16*z-4*c)
    k=(F("1.59576912"),F("1.59576913"))
    assert pi[0]>F(25,8) and k[0]**2*pi[1]<8<k[1]**2*pi[0]
    # Exact GELU: Mills lower bound at sqrt(2), then extrema at (7 +/- sqrt(33))/2.
    assert F(142,100)**2>2 and F(2,3)*F(142,100)*F(2,5)*F(3,8)<targets[0]-1
    assert F(574,100)**2<33<F(576,100)**2 and F(794,1000)**2>F(63,100)
    assert F(794,1000)*F(338,100)*F(2,5)/(1+F(31,100)+F(31,100)**2/2)<targets[2]
    assert 3*3*F(2,5)/8<targets[2] and max(4,F(6,2),F(22,16))*F(2,5)<=targets[3]

    # The exact GELU fourth bound 8/5 fails for the tanh approximation at zero.
    assert k[0]**3/2-6*k[1]*b>targets[3]
    targets=tuple(map(F,cfg["tanh_bounds"]))
    assert targets==(F(23,20),F(4,5),F(4,5),F(13,8))
    def down(x):return F((x.numerator*grid)//x.denominator,grid)
    def up(x):return -down(-x)
    def prod(*terms):
        l=h=F(1)
        for a0 in terms:
            x,y=a0 if isinstance(a0,tuple) else (a0,a0)
            t=(l*x,l*y,h*x,h*y)
            l,h=down(min(t)),up(max(t))
        return l,h
    def add(*terms):
        return sum(x[0] for x in terms),sum(x[1] for x in terms)
    def offset(x,c):return 1-c*x[1],1-c*x[0]
    def mag(x):return max(abs(x[0]),abs(x[1]))

    @lru_cache(None)
    def sigmoid(x):
        lo,hi=[v*(x+b*x**3)/2**m for v in k]
        assert 0<=lo<=hi<1
        def poly(t):return sum(t**i/factorial(i) for i in range(n+1))
        l=down(poly(lo))
        h=up(poly(hi)+hi**(n+1)/factorial(n+1)/(1-hi/(n+2)))
        for _ in range(m):
            l,h=down(l*l),up(h*h)
        return down(l/(1+l)),up(h/(1+h))

    def bounds(l,h):
        x=(l,h)
        y=(sigmoid(l)[0],sigmoid(h)[1])
        assert F(1,2)<=y[0]<=y[1]<=1
        t1=prod(k,(1+3*b*l*l,1+3*b*h*h))
        t2,t3=prod(6*b,k,x),prod(6*b,k)
        v=down(y[1]*(1-y[1])),up(y[0]*(1-y[0]))
        s2,s3,s4=prod(v,offset(y,2)),prod(v,offset(v,6)),prod(v,offset(y,2),offset(v,12))
        u1=prod(v,t1)
        u2=add(prod(s2,t1,t1),prod(v,t2))
        u3=add(prod(s3,t1,t1,t1),prod(3,s2,t1,t2),prod(v,t3))
        u4=add(prod(s4,t1,t1,t1,t1),prod(6,s3,t1,t1,t2),prod(3,s2,t2,t2),prod(4,s2,t1,t3))
        return [mag(add(prod(i,p),prod(x,q))) for i,(p,q) in
                enumerate(zip((y,u1,u2,u3),(u1,u2,u3,u4),strict=True),1)]

    cells=[(i*step,(i+1)*step,0) for i in range(int(end/step))]
    peaks=[F(0)]*4
    count=depth=0
    covered=F(0)
    while cells:
        l,h,j=cells.pop()
        obs=bounds(l,h)
        if any(v>t for v,t in zip(obs,targets,strict=True)):
            assert j<spec["max_bisections"],(l,h,obs)
            mid=(l+h)/2
            cells.extend([(mid,h,j+1),(l,mid,j+1)])
            continue
        count+=1
        covered+=h-l
        depth=max(depth,j)
        peaks=list(map(max,peaks,obs))
    assert covered==end
    assert k[0]*(1+b*end**2)>4 and k[1]*(F(1,end**2)+3*b)<1 and 6*b*k[1]<1
    tail=F(35*end**9,2**(4*end))
    assert tail<F(1,1000)
    return dict(intervals=count,max_halvings=depth,covered=str(covered),
                compact_upper_1e6=[-((-x.numerator*10**6)//x.denominator) for x in peaks],
                tail_error=str(tail),limits=cfg["tanh_bounds"])
