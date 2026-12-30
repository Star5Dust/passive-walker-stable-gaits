from fractions import Fraction as Q
from functools import lru_cache
import math,itertools
import numpy as np
import strictCD as cd, cellB as cb
from strictCD import X0,X1,RR0,RR1
limits=tuple(map(Q,('.410','1.030','1.880')))
classes=('0','10','11')
def down(x):return float(np.nextafter(x,-np.inf))
def up(x):return float(np.nextafter(x,np.inf))
def box(c,w):return down(c-w),up(c+w)
def widen(p):return down(p[0]-up(1e-10)),up(p[1]+up(1e-10))
def plus(a,b):return down(a[0]+b[0]),up(a[1]+b[1])
def minus(a,b):return down(a[0]-b[1]),up(a[1]-b[0])
def mul(a,b):
    p=[x*y for x in a for y in b]
    return down(min(p)),up(max(p))
def div(a,b):
    assert a[0]>=0 and b[0]>0
    return down(a[0]/b[1]),up(a[1]/b[0])
def const(x):return down(x),up(x)
def cosine(y):
    p=s=(1.,1.)
    for k in range(1,9):
        p=div(mul(mul(p,(y,y)),(y,y)),(2*k*(2*k-1),)*2)
        s=(minus if k%2 else plus)(s,p)
        if k==7:lo=s[0]
    return lo,s[1]
def det(x,r,z,B):
    X,_,a,b,c,d=B
    t=mul((2,2),mul(plus(const(1.065),mul(const(.095),z)),X))
    if not (X[0]>0 and t[0]>0 and t[1]<down(1.57)):return
    co=cosine(t[1])[0],cosine(t[0])[1]
    q=div(x,X)
    E=mul(mul(mul(co,co),mul(q,q)),minus(a,mul(div(mul((2,2),r),x),b)))
    F=minus(mul(a,d),mul(b,c))
    assert E[0]<=F[1] and F[0]<=E[1],('E/F',x,r,z,E,F)
    return E,up(max(map(abs,E))+up(1e-9))
def gamma(z):return Q('.018')*(Q('1.065')+Q('.095')*z)**3
Jlo,Jhi=Q('.0165'),Q('.028')
assert gamma(-1)<=Jlo and gamma(1)>=Jhi
left=(((11/12)**(1/3)-1.065)/.095,1e-12)
def endpoints(p):
    c,w=map(Q,p)
    return c-w,c+w
assert gamma(endpoints(left)[0])<Jlo<gamma(endpoints(left)[1])
def nominal(key):
    k=int(str(key).rstrip('LR'))
    a,b=Q(k-25,24),Q(k-24,24)
    for side in str(key)[len(str(k)):]:
        mid=(a+b)/2
        if side=='L':b=mid
        else:a=mid
    return a,b
def slab(key):
    if key=='L':return left
    a,b=nominal(key)
    z=float((a+b)/2),float((b-a)/2)*(1+1e-9)
    l,h=endpoints(z)
    assert l<=a<b<=h
    return z
@lru_cache(None)
def grid(n):
    ans=[]
    for a,b,start,width,cap in [(X0,X1,'.19','.13',.33),(RR0,RR1,'.016','.093',.11)]:
        h=(b-a)/n
        w=h/2*(1+1e-9)
        assert 0<w<1
        C=[a+(i+.5)*h for i in range(n)]
        o,d=Q(start),Q(width)/n
        for i,c in enumerate(C):
            l,r=endpoints((c,w))
            assert abs(c)<=cap and l<=o+i*d and r>=o+(i+1)*d
        ans.append((C,h,w))
    return tuple(zip(*ans))
def center(n,i,j):
    C=grid(n)[0]
    return C[0][i],C[1][j]
def fetch(n,i,j,z,D=None):
    D=D or (3 if n<=64 else 2)
    x,r=center(n,i,j)
    wx,wr=grid(n)[2]
    args=x,r,z[0],wx,wr,z[1],D,(cb.T2,cb.T3)[D-2],(cb.M2,cb.M3)[D-2]
    raw=np.empty(30)
    status=cb.cellB(*args,raw)
    if status:return None,status,raw,args
    B=tuple(box(*raw[k:k+2]) for k in range(18,30,2))
    row=raw[:18].copy()
    row[14:18]=B[0]+B[1]
    row[12:14]=down(row[12]),up(row[13])
    if min(row[6:8])<0 or not np.isfinite(B).all() or max(abs(row[14:]))>10:return None,7,raw,args
    return (row,B,D),0,raw,args
def resolve(n,i,j,z):
    data=fetch(n,i,j,z)[0]
    if data:return data,False
    if n>=128:
        data=fetch(n,i,j,z,3)[0]
        if data:return data,True
    kids=[fetch(n*2,2*i+p,2*j+q,z,3)[0] for p,q in itertools.product(range(2),repeat=2)]
    if any(k is None for k in kids):return None,True
    B=tuple((min(v[0] for v in col),max(v[1] for v in col)) for col in zip(*(k[1] for k in kids)))
    row=np.zeros(18)
    for q in range(8,18,2):
        row[q]=min(k[0][q] for k in kids)
        row[q+1]=max(k[0][q+1] for k in kids)
    row[:2]=[sum(v)/2 for v in B[:2]]
    assert max(abs(row[14:]))<=10
    return (row,B,'4x3'),True
def project(data,w):
    if data is None:return np.full(18,np.nan),False
    row=data[0].copy()
    if data[2]=='4x3':return row,False
    x,r,a,b,c,d,e,f=map(float,abs(row[:8]))
    wx,wr=w
    X=up(up(up(x+up(.33))+e)+wx)
    R=up(up(up(r+up(.11))+f)+wr)
    K=up(up(c*b)+up(a*d))
    def S(u,v,t):return up(up(up(u*X)+up(v*R))+up(K*t))
    ok=S(c,a,wr)<=400 and S(d,b,wx)<=400
    if not ok:row[2:6]=0
    return row,not ok
def ranges(n,row):
    hx,hr=grid(n)[1]
    i=max(0,math.floor((row[14]-X0)/hx-1e-6))
    j=max(0,math.floor((row[16]-RR0)/hr-1e-6))
    return range(i,min(n,1+math.floor((row[15]-X0)/hx+1e-6))),range(j,min(n,1+math.floor((row[17]-RR0)/hr+1e-6)))
class Stop(Exception):pass
def graph(n,I,O):
    assert n<=4096
    axes,h,w=grid(n)
    C=np.column_stack([np.asarray(axes[t])[I[:,t]] for t in (0,1)])
    assert np.all(abs(C)<=[.33,.11])
    bad=~np.isfinite(O).all(axis=1)
    assert np.isnan(O[bad]).all()
    cost=int(bad.sum())*len(I)
    if cost>4000000:raise Stop('F*N '+str(cost))
    for row in O[~bad]:
        a,b=ranges(n,row)
        cost+=len(a)*len(b)
    if cost>30000000:raise Stop('edge cap '+str(cost))
    idx=np.full((n,n),-1,np.int64)
    idx[I[:,0],I[:,1]]=np.arange(len(I))
    return cd.edges(C,O,idx,n,n,*h,*w)
def paths(H,s,d):
    sets=[H]
    for _ in range(2):
        src=np.zeros_like(H)
        src[s[H[d]]]=True
        H=src&H
        sets.append(H)
    return sets
def prune(ok,labels,sure):
    return ok & np.isin(labels,labels[ok&~sure])
def full(n):return np.indices((n,n)).reshape(2,-1).T.copy()
