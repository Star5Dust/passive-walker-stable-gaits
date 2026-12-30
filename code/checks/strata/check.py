import os,sys,time,hashlib,heapq
for k in ('OPENBLAS','OMP','MKL'): os.environ[k+'_NUM_THREADS']='1'
from fractions import Fraction as Q
from functools import lru_cache
from collections import Counter
from pathlib import Path
import numpy as np
from flint import arb as A,ctx
ctx.prec=96
start=time.monotonic()
assert __debug__
path=Path(__file__).resolve().parents[2]/'thm1_stable_gaits/logs/map.npz'
sha=hashlib.sha256(path.read_bytes()).hexdigest()
assert sha=='af58e0e871c6182fcd3e4b697450cedcaac1672c49d5b98013098800e997a234'
data=dict(np.load(path))
assert all(np.isfinite(v).all() for v in data.values())
assert data['p'].shape==(1053,2,41)
def ball(q):return A(q.numerator)/q.denominator
def hull(a,b):return ball(a).union(ball(b))
lo=list(map(Q,['.19','.016','.97']))
span=list(map(Q,['.13','.093','.19']))
def box(j,i,n,point=False):
    a=lo[j]+span[j]*i/n
    return ball(a+span[j]/(2*n)) if point else hull(a,a+span[j]/n)

# isolate cube root with rational endpoints
a,b=Q('.97'),Q('.98')
for _ in range(55):
    t=(a+b)/2
    if t**3<Q(11,12):a=t
    else:b=t
assert Q('.97')**3<a**3<Q(11,12)<b**3<Q(14,9)<Q('1.16')**3
S=hull(a,b)
star=A(1)/20;e=A(32)/100000
caps=[A(i)/1000 for i in (410,1030,1880)]
assert 410*1030*1880==793924000<800000000 and 410<=1030 and 1880**2>=410*1030==422300
def finite(*args):assert all(v.is_finite() for v in args),args
def chart(s):
    z=(s-A('1.065'))/A('.095')
    rows=['.2507425 -.0006493 -.0000267','.04024655 -.0010749 -.0000474','.54747 -.06766 .01353 -.00742 .00352','10.45 -3.45 1.55 -.55','24 -6.5 2.5']
    out=[]
    for row in rows:
        y=A(0)
        for c in reversed(row.split()):y=y*z+A(c)
        out.append(y)
    return out
def shear(v,f,g,k):
    den=1+k*v
    assert den>0
    return f*v-g*v*v/den
def U(X,R,coef):
    x,h,*fgk=coef
    v=(X-x).max(A('-.0045')).min(A('.023'))
    u=R-h+shear(v,*fgk)
    finite(u)
    return u
idx={}
for l,(i,j,k,n,m,p) in enumerate(data['keys'].tolist()):
    for I in range(i*16//n,(i+1)*16//n):
        for J in range(j*64//m,(j+1)*64//m):
            for K in range(k*8//p,(k+1)*8//p):
                assert (I,J,K) not in idx
                idx[I,J,K]=l
assert len(idx)==8192
def row(r):return tuple(map(A,r.tolist()))
C=list(map(row,data['c']));W=list(map(row,data['w']))
powers=sorted(((i,j,k) for i in range(5) for j in range(5-i) for k in range(5-i-j)),key=sum)
P=[[dict(zip(powers,row(r))) for r in pair] for pair in data['p']]
E=[row(pair[:,-1]) for pair in data['p']]
cache={}
def reduced(l,s,comp,d):
    # d=-1 value or physical partial 0,1
    key=(l,id(s),comp,d)
    if key in cache and cache[key][0] is s:return cache[key][1]
    z=(s-C[l][2])/W[l][2]
    assert abs(z)<1
    p=P[l][comp]
    D=4-(d>=0)
    result=[]
    for i in range(D+1):
        cs=[]
        for j in range(D-i+1):
            u=i+(d==0);v=j+(d==1)
            h=p[u,v,D-i-j]
            for k in reversed(range(D-i-j)):h=h*z+p[u,v,k]
            cs.append(h if d<0 else h*(u if d==0 else v)/W[l][d])
        result.append(cs[::-1])
    cache[key]=s,result[::-1]
    return cache[key][1]
def evaluate(l,s,Z,comp,d=-1):
    x,y=Z
    h=A(0)
    for line in reduced(l,s,comp,d):
        t=line[0]
        for c in line[1:]:t=t*y+c
        h=h*x+t
    err=E[l][comp]
    if d>=0:err=err/(W[l][d]*(1-abs(Z[d]).upper()))
    ans=h+A(0,err.upper())
    finite(ans)
    return ans
def inputs(i,j,n,s,point=False):
    l=idx[(2*i+1)*8//n,(2*j+1)*32//n,int(((s-loA)*8/widthA).mid().floor().unique_fmpz())]
    x,r=axis(0,i,n,point),axis(1,j,n,point)
    Z=tuple((v-c)/w for v,c,w in zip((x,r,s),C[l],W[l]))
    assert all(abs(v)<1 for v in Z),(l,i,j,n,Z)
    return l,Z[:2],x,r
axis=lru_cache(None)(box)
loA=ball(lo[2]);widthA=ball(span[2])
def bounds(v):
    finite(v)
    return int(v.lower().ceil().unique_fmpz())-1,int(v.upper().floor().unique_fmpz())
def graph(cells,n,s):
    G={};info={}
    scales=[n/ball(v) for v in span[:2]]
    ox,oy=map(ball,lo[:2])
    for i,j in cells:
        l,Z,x,r=inputs(i,j,n,s)
        X=evaluate(l,s,Z,0);R=evaluate(l,s,Z,1)
        L,H=bounds((X-ox)*scales[0]);B,T=bounds((R-oy)*scales[1])
        G[i,j]=[(u,v) for u in range(max(0,L),min(n,H+1)) for v in range(max(0,B),min(n,T+1)) if (u,v) in cells]
        info[i,j]=l,Z,x,r,X,R
    return G,info
def cycles(G):
    rev={v:[] for v in G}
    for v,W0 in G.items():
        for w in W0:rev[w].append(v)
    seen=set();order=[]
    for v in G:
        if v in seen:continue
        stack=[(v,False)]
        while stack:
            w,done=stack.pop()
            if done:order.append(w)
            elif w not in seen:
                seen.add(w);stack.append((w,True))
                stack.extend((u,False) for u in G[w] if u not in seen)
    out=[]
    for v in reversed(order):
        if v not in seen:continue
        seen.remove(v);stack=[v];cc=[]
        while stack:
            w=stack.pop();cc.append(w)
            for u in rev[w]:
                if u in seen:seen.remove(u);stack.append(u)
        if len(cc)>1 or v in G[v]:out.append(cc)
    return out
def initial():return {(i,j) for i in range(192) for j in range(192)}
def split(cells):return {(2*i+a,2*j+b) for i,j in cells for a in (0,1) for b in (0,1)}
def level(cells,n,s):
    G,info=graph(cells,n,s);cc=cycles(G)
    cy={v for c in cc for v in c}
    gap=min(min(i,j,n-1-i,n-1-j) for i,j in cy)
    assert gap>0
    return G,info,cc,cy,gap
def runA():
    cells=initial();coef=chart(S);n=192
    while n<=8192:
        G,I,cc,cy,gap=level(cells,n,S)
        margin={v:(star-I[v][3].upper(),-e-U(*I[v][4:],coef).upper()) for v in cy}
        drop=[c for c in cc if all(any(t>0 for t in margin[v]) for v in c)]
        gone={v for c in drop for v in c}
        keep=cy-gone
        H={v for v in keep if not I[v][3].lower()>=star or not U(*I[v][4:],coef).lower()>=e}
        sizes=[len(H)]
        for _ in range(2):
            H={v for v in H if any(w in H for w in G[v])};sizes.append(len(H))
        print('A',n,len(cells),len(cy),len(cc),gap,len(drop),len(gone),[min((float(margin[v][d].lower()) for v in gone if margin[v][d]>0),default=None) for d in (0,1)],sizes,flush=True)
        if not H and gap>0:
            assert not H and gap>0
            return n,gone,keep
        cells=split(keep);n*=2
    raise AssertionError('A')
def runB(M=48,N=768):
    top=[[] for _ in caps];ugap=A(1);allgap=N
    for k in range(M):
        cache.clear();s=box(2,k,M);coef=chart(s)
        cells=initial();n=192
        while True:
            G,I,cc,cy,gap=level(cells,n,s)
            print('level',k,n,len(cells),len(cy),len(cc),gap,'drop=0/0 margins=- H=-')
            if n==N:break
            assert n<N
            cells=split(cy);n*=2
        assert gap>0
        allgap=min(allgap,gap)
        best=[None]*3;counts=[0]*3
        for v in sorted(cy):
            l,Z,x,r,X,R=I[v]
            dx,dr=[evaluate(l,s,Z,0,d) for d in (0,1)]
            angle=2*s*X
            assert X>0
            cosine=angle.cos()
            det=abs(cosine*cosine*(x/X)**2*(dx-2*r*dr/x)).upper()
            finite(det,angle)
            for c,possible in enumerate((not r.lower()>=star,not r.upper()<star and not R.lower()>=star,not r.upper()<star and not R.upper()<star)):
                if not possible:continue
                counts[c]+=1
                if c==2:
                    delta=U(X,R,coef).lower()-e
                    assert delta>0,(k,v,delta)
                    ugap=ugap.min(delta.lower())
                if best[c] is None or det>best[c][0]:
                    best[c]=(det,v,2*X.rad(),2*R.rad(),angle.lower(),angle.upper())
                h=top[c];item=(det,k,v)
                if len(h)<10:heapq.heappush(h,item)
                elif det>h[0][0]:heapq.heapreplace(h,item)
        print('B',k,counts,best,flush=True)
        for c,res in enumerate(best):
            if res:assert res[0]<=caps[c],(k,c,res)
    print('B margins',allgap,ugap,[caps[i]-max(h)[0] if h else None for i,h in enumerate(top)])
    return top

def samples():
    print('sha256',sha,'sA',S,'flags',sys.argv)
    assert bounds(A(2))==(1,2)
    # separate analytic check on all v and s
    gaps=[]
    for i in range(48):
        _,h,f,g,k=chart(box(2,i,48))
        for j in range(16):
            v=hull(Q(-45,10000)+Q(275*j,160000),Q(-45,10000)+Q(275*(j+1),160000))
            u=star-h+shear(v,f,g,k)
            finite(u)
            assert u>e
            gaps.append((u-e).lower())
    print('analytic u-e',min(gaps))
    n,gone,keep=runA()
    assert len(gone)>=20 and len(keep)>=20
    out=[]
    for label,cells in [('gone',gone),('keep',keep)]:
        vs=sorted(cells)
        for j in range(20):out.append((label,-1,n,*vs[(2*j+1)*len(vs)//40]))
    top=runB()
    for label,h in zip(('0','10','11'),top):
        assert len(h)==10
        print('peak',label,max(h))
        for det,k,v in sorted(h,reverse=True):out.append((label,k,768,*v))
    print('product gap',Q(8,10)-Q(793924,1000000),'seconds',time.monotonic()-start,'sha256',sha)
    (Path(__file__).resolve().parent/'logs/points.txt').write_text(''.join(' '.join(map(str,line))+'\n' for line in out))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    if 'bad-index' in sys.argv:idx[0,0,0]=1052;inputs(0,0,192,S)
    elif 'bad-cap' in sys.argv:caps[0]=A('.1');samples()
    else:samples()
