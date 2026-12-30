"""Bound U of all cyclic cells of the last levels, recomputed from the stored enclosures (Arb, 160 bits, end points). Classes and constants in Fraction."""
from common import *
from flint import arb,ctx
ctx.prec=160
t0=time.process_time()
def mul(a,b):
    p=[x*y for x in a for y in b];l=h=p[0]
    for x in p[1:]:l=l.min(x);h=h.max(x)
    return l,h
def aq(q):q=Q(q);return arb(q.numerator)/q.denominator
c1,c2=aq('1.065'),aq('.095')
def top(x):   # upper bound in Arb as an exact Fraction
    m,e=x.upper().man_exp();return Q(int(m))*Q(2)**int(e)
best=[None]*3;cnt=[0]*3;ncell=ncmp=0;worst=-9;tight=9;top100=0;ef=0
second=[]
for k in map(str,range(1,49)):
    N=load('node'+k);z,wz=[float.fromhex(h) for h in N['zhex']]
    for n,I,R,_,_,S in cells(k):pass
    st=S['stats'];(cx,_,wx),(cr,_,wr)=grid(n);pos={tuple(c):t for t,c in enumerate(I.tolist())}
    saved=[{tuple(v['ij']):v['U'] for v in q} for q in st['top']]
    assert N['top']==st['top'] and N['n']==n
    s=(c1+c2*(arb(z)-arb(wz)),c1+c2*(arb(z)+arb(wz)));num=[0]*3;mx=[Q(0)]*3;mine=[{},{},{}]
    for ij in map(tuple,S['I']):
        X,Rp,Xx,Xr,Rx,Rr=R[pos[ij]][1];i,j=ij;ncell+=1
        x=(arb(float(cx[i]))-arb(wx),arb(float(cx[i]))+arb(wx));r=(arb(float(cr[j]))-arb(wr),arb(float(cr[j]))+arb(wr))
        X,Xx,Xr,Rx,Rr=[tuple(map(arb,v)) for v in (X,Xx,Xr,Rx,Rr)]
        t=(2*s[0]*X[0],2*s[1]*X[1]);assert X[0]>0 and t[0]>0 and t[1]<aq('1.57')
        cc=(t[1].cos()**2,t[0].cos()**2);q=((x[0]/X[1])**2,(x[1]/X[0])**2)
        y=mul((2*r[0]/x[1],2*r[1]/x[0]),Xr);E=mul(mul(cc,q),(Xx[0]-y[1],Xx[1]-y[0]))
        a,b=mul(Xx,Rr),mul(Xr,Rx);F=(a[0]-b[1],a[1]-b[0]);assert not (E[0]>F[1] or F[0]>E[1]);ef+=1
        U=max(top(abs(E[0])),top(abs(E[1])))+Q('1e-9')
        rl,rh=Q(float(cr[j]))-Q(wr),Q(float(cr[j]))+Q(wr);pl,ph=map(Q,Rp)
        fl=(rl-PAD<=RS,rh+PAD>=RS and pl-PAD<=RS,rh+PAD>=RS and ph+PAD>=RS);assert any(fl)
        for h in range(3):
            if not fl[h]:continue
            num[h]+=1;assert U<=LIM[h],(k,ij,h,float(U));mine[h][ij]=U
            if ij in saved[h]:
                ncmp+=1;g=Q(saved[h][ij])-U;assert g>=0,(k,ij,h,float(g));worst=max(worst,float(g));tight=min(tight,float(g))
            if best[h] is None or U>best[h][0]:best[h]=(U,k,ij)
    assert num==st['counts'],(k,num,st['counts'])
    for h in range(3):
        cnt[h]+=num[h];assert len(saved[h])==min(100,num[h]) and set(saved[h])<=set(mine[h])
        assert all(Q(v)<=LIM[h] for v in saved[h].values())
        if num[h]>100:   # cells without a stored U must not exceed the 100th stored one
            m=Q(min(saved[h].values()));assert all(u<=m for c,u in mine[h].items() if c not in saved[h]);top100+=1
print('cyclic cells of the last levels',ncell,'per class',cnt,'compared with a stored U',ncmp,'stored minus recomputed, least/largest',tight,worst)
print('E and F meet',ef,'; cells without a stored U do not exceed the 100th, groups',top100)
for h in range(3):print('class',('0','10','11')[h],'largest U',float(best[h][0]),'slice',best[h][1],'cell',best[h][2],'margin',float(LIM[h]-best[h][0]))
print('PASS CPU',time.process_time()-t0)
