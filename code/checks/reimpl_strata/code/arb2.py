"""Jet.t and Jet.z are the x and r columns, respectively."""
from strictS1_arb import A,Jet,chart,step,rhs,zero,ctx
from fractions import Fraction as Q
ctx.prec=96
def ball(q):
    q=Q(q)
    return A(q.numerator)/q.denominator
def span(a,b):return ball(a).union(ball(b))
def init(x,r,s,g):
    a=s*x
    w=-((r*a*a+1-(a-g).cos())*2).sqrt()
    return [a,w,a*2,(1-(a*2).cos())*w]
def finish(Y,s,g):
    b=-Y[0]
    assert b.v>0
    w=(b*2).cos()*Y[1]
    return b/s,(w*w/2+(b-g).cos()-1)/(b*b)
def crossing(B,D,h,num,first):
    G,V=B[2]-2*B[0],B[3]-2*B[1]
    a=b=None
    for j in range(num):
        l,r=h*j/num,h*(j+1)/num
        U=span(l,r)
        first=first and V(U)>0
        if first or not G(U).contains(0) or V(U)<0:
            if a is not None:break
            continue
        if a is None:a=l
        b=r
    if a is None:return
    assert V(span(a,b))>0 and G(ball(a))<0 and G(ball(b))>0
    def at(F):
        H,L=F[2]-2*F[0],F[3]-2*F[1]
        q=span(a,b)
        for _ in range(7):
            m=q.mid()
            assert m>=0 and m<=ball(h) and L(q)>0
            q=q.intersection(m-H(m)/L(q))
        return [p(q) for p in F]
    return at(B),at(D),b
def integrate(x,r,z):
    Z=Jet(z)
    s=Z*A('.095')+A('1.065')
    g=s*s*s*A('.018')
    Y=init(Jet(x,A(1)),Jet(r,zero,A(1)),s,g)
    X=[a for col in zip(*(y.row() for y in Y)) for a in col]
    C=[a.v for a in init(Jet(x.mid()),Jet(r.mid()),s,g)]
    dx,dr=x-x.mid(),r-r.mid()
    def tight(C,X):
        return [c.intersection(m+dx*u+dr*v) for c,m,u,v in zip(X,C,X[4:],X[8:])]+X[4:]
    elapsed=Q(0)
    for k in range(80):
        X=tight(C,X)
        for i in (5,6,4,3,7,2):
            h=Q(i,20)
            try:
                B=step(X,g.row(),ball(h))
                D=step(C,[g.v],ball(h))
            except (AssertionError,ArithmeticError,ValueError):continue
            for num in (16,64):
                try:
                    hit=crossing(B,D,h,num,k==0)
                    if hit is None:
                        X,C=[p(ball(h)) for p in B],[p(ball(h)) for p in D]
                        elapsed+=h
                        break
                    Y,M,b=hit
                    assert elapsed+b<=14
                    R=rhs(Y,g.row())
                    for j in (4,8):
                        dq=-(Y[j+2]-2*Y[j])/(Y[3]-2*Y[1])
                        for a in range(4):Y[j+a]+=R[a]*dq
                    Y=tight(M,Y)
                    xx,rr=finish([Jet(*q) for q in zip(Y,Y[4:],Y[8:])],s,g)
                    mx,mr=finish([Jet(v) for v in M],s,g)
                    def cut(o,m):return o.v.intersection(m.v+o.t*dx+o.z*dr)
                    X1,R1=cut(xx,mx),cut(rr,mr)
                    a0,b0,_=chart(Jet(zero),Z)
                    t=X1-a0.v
                    l,u=A('-.0045'),A('.023')
                    pieces=[]
                    if not t>l:pieces.append(l)
                    if not (t<l or t>u):pieces.append(t.intersection(l.union(u)))
                    if not t<u:pieces.append(u)
                    vals=[R1-b0.v+chart(Jet(v),Z)[2].v for v in pieces]
                    U=vals[0]
                    for v in vals[1:]:U=U.union(v)
                    res=X1,R1,xx.t,xx.z,U
                    assert all(v.is_finite() for v in res)
                    return res
                except (AssertionError,ArithmeticError,ValueError):continue
            else:continue
            break
        else:return
        if elapsed>=14:return
def run(x,r,z):
    try:return integrate(x,r,z)
    except (AssertionError,ArithmeticError,ValueError):return None
