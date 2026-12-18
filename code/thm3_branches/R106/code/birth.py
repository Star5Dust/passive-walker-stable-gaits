from model import *
from flint import arb_mat as Mat
from functools import lru_cache
import numpy as np
import seed
ctx.cap=8
Z=A(0);O=A(1)
I=Mat([[int(i==j) for j in range(24)] for i in range(24)])
def col(x):return Mat([[v] for v in x])
def vec(x):return [r[0] for r in x.tolist()]
def mid(M):return Mat([[v.mid() for v in row] for row in M.tolist()])
def lo(x):return float(x.lower())
def hi(x):return float(x.upper())
def bounds(x):return [lo(x),hi(x)]
def dvec(w):return [O]+w[12:23]
idx=ids(4,6)
@lru_cache(None)
def load(k):
    u,v=[plan.read(file(k,o)) for o in range(2)]
    need(u['k']==v['k']==k and u['o']==0 and v['o']==1 and v['tail']>0,'cache')
    return [[dec(x) for x in a+b] for a,b in zip(u['coefs'],v['coefs'])]
@lru_cache(None)
def diff(k,ds):
    if not ds:return load(k)
    j=ds[-1]
    inds=[idx.index(tuple(x+int(i==j) for i,x in enumerate(p))) for p in idx if sum(p)<=6-len(ds)]
    return [[row[l]*idx[l][j] for l in inds] for row in diff(k,ds[:-1])]
def evenodd(f,b,r,n):
    c=[f[j] for j in range(n+1)]
    c[n-1]+=n*r*c[n]
    return tuple(sum(c[j]*(b**((j-i)//2)) for j in range(i,n+1,2)) for i in (0,1))+tuple(sum(((j-i)//2)*c[j]*(b**((j-i)//2-1)) for j in range(i+2,n+1,2)) for i in (0,1))
parents=[]
for p in idx[1:]:
    j=next(i for i,v in enumerate(p) if v)
    parents.append((idx.index(tuple(x-int(i==j) for i,x in enumerate(p))),j))
def system(w,b,hess=False):
    r=ball(b.abs_upper().sqrt())
    J=Mat(24,24);F=Mat(24,1);B=Mat(24,1);data=[]
    for k in range(4):
        t=3*k;u=w[t:t+3]+[w[-1]];v=dvec(w)[t:t+3]+[Z]
        need(all(y.contains(x+r*d) for x,d,y in zip(u,v,domain(k))),'domain',k,u,v)
        X=[S([x-c,d]) for x,c,d in zip(u,center(k),v)]
        mon=[S([1])]
        for l,j in parents:mon.append(mon[l]*X[j])
        def evald(ds):
            return [evenodd(sum(a*x for a,x in zip(row,mon)),b,r,6-len(ds)) for row in diff(k,ds)]
        L=evald(())
        G=[evald((j,)) for j in range(4)]
        H={(i,j):evald((i,j)) for i in range(3) for j in range(i,4)} if hess else {}
        data.append((G,H))
        for i,(e,o,eb,ob) in enumerate(L):
            p=t+i;q=p+12
            F[p,0]=e;F[q,0]=o;B[p,0]=eb;B[q,0]=ob
            for j,l in enumerate([t,t+1,t+2,23]):
                a,c=G[j][i][:2]
                J[p,l]=a;J[q,l]=c
                if 0<l<12:J[p,11+l]=b*c;J[q,11+l]=a
            if i<2:
                l=(p+3)%12;s=1 if k<3 else -1
                F[p,0]-=w[l];J[p,l]-=O
                F[q,0]-=s*dvec(w)[l]
                if l:J[q,11+l]-=s
    return F,J,B,data
def start():
    return z0+list(map(A,seed.direction(seed.p4,seed.g3).ravel()[1:]))+[g0]
def solve(b,w):
    for _ in range(3):
        F,J,B,_=system(w,b)
        C=mid(mid(J).inv())
        w=vec(mid(col(w)-C*F))
    return w
def anchor():
    w=z0+[Z]*11+[g0]
    _,J,_,_=system([x+A(0,'1e-23') for x in w],Z)
    L=Mat([[J[i,j] for j in range(12)] for i in range(12)])
    for i in (9,10):L[i,i-9]+=2
    # find invertible minor after dropping first column
    for l in range(12):
        rows=[i for i in range(12) if i!=l]
        try:v=Mat([[L[i,j] for j in range(1,12)] for i in rows]).solve(col([-L[i,0] for i in rows]))
        except ZeroDivisionError:continue
        return [x+A(0,'1e-23') for x in z0]+vec(v)+[g0+A(0,'1e-23')],l
    raise ValueError('kernel')
if __name__=='__main__':
    a,l=anchor();print(l,a)
    for b in (Z,A('9e-10')):
        w=solve(b,start());F,J,B,_=system(w,b)
        C=mid(mid(J).inv())
        print('w',w,'slope',vec(-C*B),'err',vec(C*F))
