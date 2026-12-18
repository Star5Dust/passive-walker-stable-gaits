"""Patch for review R088 item 2 + missing assertions.
(i) |mu_u mu_s|<1, phases distinct from tangency point.
(ii) homoclinic orbit never lands on the periodic orbit: Q=P^n satisfies ||C DQ B - diag(U,S)||<=e on the box
     |x-p0|<=2e-9 (P2: preimage of intermediate box), so z->C(Q-p0) is injective on any convex set of local coords |z|<=R1
     (|Q(z)-Q(z')|_i >= (|S|-e)|z-z'|, since |U|>|S|).  If the true end node equals p0(gamma) then, going back by Q, every
     earlier node inside |z|<=R1 equals p0.  We exhibit a node inside with certified distance > 0."""
from check import *
def go(n):
    X,g,k=data(n);N=len(X)
    rows=[list(map(A,json.loads(l))) for l in open('logs/jets%d.jsonl'%n)]
    for row in rows:
        assert all(row[i]>0 for i in range(5))
    J=[[Jet2(row[i],row[i+1:i+4],row[i+4:i+10],3) for i in (5,15)] for row in rows]
    W=[expand(j,A('2e-9'),A('3e-14')) for j in J[:n]]
    L=W[0] if n==1 else compose(W[0],W[1])
    u,s,V=eig(dp(L));B=V.mid();C=B.inv();U,S=u.mid(),s.mid()
    e=norm(C*dp(L)*B-M([[U,0],[0,S]]))
    assert abs(S)-e>0 and abs(u*s)<1
    r=A('5e-11')                       # rigorous bound for |p0(gamma)-X0| and node radius 4e-12 < r
    # largest local radius R1 with all points (and the P2 intermediate images) inside the 2e-9 boxes
    nb=norm(B); R1=(A('2e-9')-r)/nb
    if n==2:
        den=norm(dp(W[0])*B)
        assert den>0
        R1=min(R1,(A('2e-9')-r)/den,key=lambda t:float(t))
    pb=A('2e-13') ; rad=norm(C)*(A('4e-12')+pb)   # periodic bound from check: <1.7e-13
    found=None
    for m in range(N-1,n,-n):           # nodes of the same phase as the end node
        z=C*col([X[m][a]-X[0][a] for a in range(2)]); size=norm(z)
        if not size+rad<R1:break
        low=max(abs(z[0,0]),abs(z[1,0]),key=lambda t:float(t))-rad
        if low>0:found=(m,size,low)
    print('n',n,'|mu_u mu_s|',abs(u*s),'e',e,'|S|-e',abs(S)-e,'R1',R1,'node',found)
    assert found is not None
    for i in range(n):
        d=max(abs(X[n+0][0]*0+X[j][0]-X[i][0]) for j in [k]);print('angle distance to phase',i,d);assert d>A('0.0021')
for n in (1,2):go(n)
print('PASS')
