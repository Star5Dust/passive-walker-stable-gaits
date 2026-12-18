from flow import *
import json
def col(v):return M([[t] for t in v])
def norm(C):return max(sum(abs(x).upper() for x in row).upper() for row in C.tolist())
def ball(r):return A(0,A(r).abs_upper())
def eye(n):return M([[int(i==j) for j in range(n)] for i in range(n)])
def eig(D):
    t=D.trace();d=(t*t-4*D.det()).sqrt()
    u,s=(t-d)/2,(t+d)/2
    return u,s,M([[1,1],[(v-D[0,0])/D[0,1] for v in [u,s]]])
def dp(J):return M([j.d[:2] for j in J])
def dg(J):return col([j.d[2] for j in J])
def expand(J,r,g):
    h=[ball(r)]*2+[ball(g)]
    return [Jet2(j.v,[j.d[i]+sum(j.hess(i,k)*h[k] for k in range(3)) for i in range(3)],j.s,3) for j in J]
def compose(J,K):
    L=dp(K)*dp(J);G=dp(K)*dg(J)+dg(K)
    V=[j.d for j in J]+[[Z,Z,A(1)]]
    return [Jet2(k.v,L.tolist()[i]+[G[i,0]],[sum(k.d[l]*J[l].hess(a,b) for l in range(2))+sum(k.hess(l,m)*V[l][a]*V[m][b] for l in range(3) for m in range(3)) for a,b in k._pairs()],3) for i,k in enumerate(K)]
def local(n,X,J,W,g):
    R=A('1.5e-10')
    L=W[0] if n==1 else compose(W[0],W[1])
    u,s,V=eig(dp(L));B=V.mid();C=B.inv()
    print('eig',u,s,V)
    assert u<-1 and -1<s and s<0
    # periodic point within r by separate contraction
    r=A('5e-11')
    E=eye(2*n);F=M(2*n,1);G=M(2*n,1)
    for i in range(n):
        for j in range(2):
            k=2*i+j;F[k,0]=J[i][j].v-X[(i+1)%n][j];G[k,0]=W[i][j].d[2]
            for l in range(2):E[k,(2*((i-1)%n))+l]-=W[i][j].d[l]
    # rows in output order, reorder unknowns to next-point first
    D=E.mid().inv();err=norm(eye(2*n)-D*E)
    pbound=(norm(D*F)+norm(D*G)*g)/(1-err)
    pg=norm(D*G)/(1-err)
    print('periodic',err,pbound,pg)
    assert err<1 and pbound<r
    assert norm(B)*R+r<A('2e-9')
    if n==2:
        print('intermediate',norm(dp(W[0])*B)*R+r)
        assert norm(dp(W[0])*B)*R+r<A('2e-9')
    U=u.mid();S=s.mid()
    e=norm(C*dp(L)*B-M([[U,0],[0,S]]))
    H=norm(C)*max(sum(abs(j.hess(a,b)).upper() for a in range(3) for b in range(3)).upper() for j in L)
    h=H*norm(B)**2; m=H*norm(B)*(1+pg)
    c=max(abs(S),1/abs(U)).upper()+e
    assert c<1
    # free boundary row t, hence ||z_t||<=1
    ft=e/(1-c);ftt=h/(1-c);fg=m*R/(1-c);ftg=(m+h*fg)/(1-c)
    print('tail',B,C,e,c,h,m,ft,ftt,fg,ftg)
    small=[expand(j,pbound,g) for j in J[:n]]
    u,s,V=eig(dp(small[0]) if n==1 else dp(small[1])*dp(small[0]))
    print('tight',u,s,V)
    best=A(1)
    for i in range(139):
        for j in range(139-i):
            if i+j:best=best.min(abs(s**(2*i)*u**(2*j)-1).lower())
    print('nonres',best);assert best>0
    return C,R,ft,ftt,fg,ftg
def run(n):
    X,g,k=data(n);N=len(X);d=2*N+1
    ga=A('3e-14');aa=A('2e-12');r=A('5e-11')
    rows=[list(map(A,json.loads(line))) for line in open('logs/jets%d.jsonl'%n)]
    assert len(rows)==N-1
    print('event',*[min(row[i].lower() for row in rows) for i in range(5)])
    J=[[Jet2(row[i],row[i+1:i+4],row[i+4:i+10],3) for i in (5,15)] for row in rows]
    W=[expand(j,A('2e-9') if i<n else r,ga) for i,j in enumerate(J)]
    det=min(dp(w).det().lower() for w in W)
    print('det',det);assert det>0
    C,R,ft,ftt,fg,ftg=local(n,X,J,W,ga)
    I=eye(d)
    def system(rad,shift=None):
        A1=M(d,d);F=M(d,1);G=M(d,1);T=M(d,1)
        for i,jets in enumerate(J):
            z=(i+1)%n if i<n else i+1
            for b,j in enumerate(expand(jets,rad,ga)):
                if shift is not None:
                    j.d=[jets[b].d[a]+sum(j.hess(a,c)*shift[2*i+c,0] for c in range(2)) for a in range(3)]
                l=2*i+b
                F[l,0]=j.v-X[z][b]
                G[l,0]=j.d[2]
                for a in range(2):A1[l,2*i+a]=j.d[a]
                A1[l,2*z+b]-=1
                if z==k and b==1:A1[l,d-1]=-1
        for b,z in enumerate([n,N-1]):
            l=d-3+b
            v=C*col([X[z][a]-X[0][a] for a in range(2)])
            width=sum(abs(C[b,a]) for a in range(2))*2*rad
            print('endpoint',v[b,0],abs(v[b,0])+width)
            assert abs(v[b,0])+width<R
            F[l,0]=v[1-b,0]+ball(ft*abs(v[b,0]))
            G[l,0]=ball(fg)
            for a in range(2):
                A1[l,2*z+a]=C[1-b,a]+ball(ft)*C[b,a]
                A1[l,a]=-A1[l,2*z+a]
        A1[d-1,2*k]=1;T[d-1,0]=1
        D=A1.mid().inv().mid();E=I-D*A1;err=norm(E)
        base=D*F
        print('bvp',norm(D),err,norm(base),norm(D*G),norm(D*T))
        assert err<1
        if shift is None:
            inc=norm(base)+norm(D*G)*ga+norm(D*T)*aa+err*rad
            print('inclusion',inc)
            assert inc<rad
        def solve(Y):
            b=D*Y
            v=b+col([ball(norm(b)*err/(1-err))]*d)
            for _ in range(5):v=b+E*v
            return v
        v=solve(T);w=solve(-G);y=solve(-F)
        print('solutions',norm(y),norm(v),norm(w),y[d-1,0],v[d-1,0],w[d-1,0])
        return v,w,y,solve
    v,w,y,solve=system(A('4e-12'))
    def second(v,w,mixed):
        b=M(d,1)
        for i,jets in enumerate(J):
            z=[v[2*i+l,0] for l in range(2)]+[Z]
            t=[w[2*i+l,0] for l in range(2)]+[A(int(mixed))]
            for l,j in enumerate(jets):
                b[2*i+l,0]=-sum(j.hess(a,c)*z[a]*t[c] for a in range(3) for c in range(3))
        for l,i in enumerate([n,N-1]):
            def tangent(x):return sum(C[l,a]*(x[2*i+a,0]-x[a,0]) for a in range(2))
            b[d-3+l,0]=tangent(v)*(ball(ftt)*tangent(w)+(ball(ftg) if mixed else Z))
        return solve(b)[d-1,0]
    Aaa=second(v,v,False);Aag=second(v,w,True)
    print('second',Aaa.lower(),Aaa.upper(),Aag.lower(),Aag.upper())
    assert Aaa>0 and w[d-1,0]<0
    assert abs(X[k][0]-X[0][0])>A('0.0021')
    print('slope',v[2*k+1,0])
    vc,_,_,_=system(A('4e-12'),y)
    print('center',vc[d-1,0])
    L=M([[v[d-1,0],w[d-1,0]],[Aaa,Aag]])
    D=L.mid().inv().mid()
    E=eye(2)-D*L
    b=D*col([y[d-1,0],vc[d-1,0]])
    for i,rr in enumerate([aa,ga]):
        val=(abs(b[i,0])+abs(E[i,0])*aa+abs(E[i,1])*ga)/rr
        print('ratio',i,val.upper())
        assert val<1
    print('centers',g,X[k],X[:n])
if __name__=='__main__':run(int(sys.argv[1]))


