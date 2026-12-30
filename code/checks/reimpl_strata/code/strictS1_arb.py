"""Direct Arb integration for (S1). All numerical proof tests use balls."""
from flint import arb as A, arb_series as S, arb_poly as P, ctx
import time,sys
ctx.prec=96
N=18
ctx.cap=N+2
if not __debug__: sys.exit('enable assertions')
zero=A(0)
class Jet:
    def __init__(self,a,b=zero,c=zero): self.v,self.t,self.z=a,b,c
    def __add__(x,y):
        if not isinstance(y,Jet):return Jet(x.v+y,x.t,x.z)
        return Jet(x.v+y.v,x.t+y.t,x.z+y.z)
    __radd__=__add__
    def __neg__(x):return Jet(-x.v,-x.t,-x.z)
    def __sub__(x,y):return x+-y
    def __rsub__(x,y):return -x+y
    def __mul__(x,y):
        if not isinstance(y,Jet):return Jet(x.v*y,x.t*y,x.z*y)
        return Jet(x.v*y.v,x.t*y.v+x.v*y.t,x.z*y.v+x.v*y.z)
    __rmul__=__mul__
    def __truediv__(x,y):
        if not isinstance(y,Jet):return x*(A(1)/y)
        a=x.v/y.v
        return Jet(a,(x.t-a*y.t)/y.v,(x.z-a*y.z)/y.v)
    def cos(x):
        s,c=x.v.sin_cos()
        return Jet(c,-s*x.t,-s*x.z)
    def sqrt(x):
        assert x.v>0
        a=x.v.sqrt()
        return Jet(a,x.t/(2*a),x.z/(2*a))
    def row(x):return x.v,x.t,x.z
def chart(t,z):
    def poly(s):
        a=Jet(zero)
        for v in reversed(s.split()):a=a*z+A(v)
        return a
    f=poly('.54747 -.06766 .01353 -.00742 .00352')
    g=poly('10.45 -3.45 1.55 -.55')
    k=poly('24 -6.5 2.5')
    assert (1+k*t).v>0
    return poly('.2507425 -.0006493 -.0000267'),poly('.04024655 -.0010749 -.0000474'),f*t-g*t*t/(1+k*t)
def init(t,z,u):
    a,b,c=chart(t,z)
    s=z*A('.095')+A('1.065')
    g=s*s*s*A('.018')
    x=s*(a+t)
    w=-(((b+u-c)*x*x+1-(x-g).cos())*2).sqrt()
    return [x,w,x*2,(1-(x*2).cos())*w],s,g
def finish(Y,s,g,z):
    x=-Y[0]
    assert x.v>0
    w=(x*2).cos()*Y[1]
    r=(w*w/2+(x-g).cos()-1)/(x*x)
    t=x/s-chart(Jet(zero),z)[0]
    assert t.v>A('-.0045') and t.v<A('.023')
    _,b,c=chart(t,z)
    return t,r-b+c
# Rows: state followed by each variational column. Same RHS for Picard
# enclosure and formal time series. gamma is constant in time.
def rhs(X,g):
    x,w,y,v=X[:4]
    sn,cs=(x-g[0]).sin_cos()
    sy,cy=y.sin_cos()
    a=w*w-cs
    R=[w,sn,v,sn+a*sy]
    for j in range(1,len(g)):
        b,d,e,f=X[4*j:4*j+4]
        q=b-g[j]
        R.extend([d,cs*q,f,cs*q+(2*w*d+sn*q)*sy+a*cy*e])
    return R
def series(X,g):
    Y=[S([x]) for x in X]
    for k in range(1,N+1):
        for y,r in zip(Y,rhs(Y,g)): y[k]=r[k-1]/k
    return Y
def slab(X,g,h):
    U=zero.union(h)
    B=X
    for _ in range(24):
        W=[x+U*r for x,r in zip(X,rhs(B,g))]
        if all(b.contains_interior(w) for b,w in zip(B,W)):return B
        B=[w+A(0,w.rad()/4+A('1e-14')) for w in W]
    raise ArithmeticError('Picard')
def step(X,g,h):
    B=slab(X,g,h)
    R=series(B,g)
    C=series(X,g)
    return [P([c[i] for i in range(N)]+[r[N]]) for c,r in zip(C,R)]
def run(t,z,side):
    u=side*A('.00032')
    T=Jet(t,A(1));Z=Jet(z,zero,A(1))
    X,s,g=init(T,Z,u)
    C,sc,gc=init(Jet(t.mid()),Jet(z.mid()),u)
    X=[a for r in zip(*(x.row() for x in X)) for a in r]
    C=[x.v for x in C]
    def tight(C,X):
        for j,c in enumerate(C):
            X[j]=X[j].intersection(c+X[j+4]*(t-t.mid())+X[j+8]*(z-z.mid()))
    h=A(1)/4
    for k in range(28):
        tight(C,X)
        B=step(X,g.row(),h)
        D=step(C,[gc.v],h)
        G=B[2]-2*B[0]
        V=B[3]-2*B[1]
        # Every subinterval either excludes a root, has negative slope,
        # or belongs to the single upward crossing (apart from liftoff).
        hit=False
        for j in range(16):
            U=(h*j/16).union(h*(j+1)/16)
            if not G(U).contains(0) or V(U)<0:continue
            if k==j==0 and V(U)>0:continue
            assert V(U)>0 and G(zero)<0 and G(h)>0,(k,j,G(U),V(U))
            hit=True
        if hit:
            def at(F):
                H=F[2]-2*F[0]
                L=F[3]-2*F[1]
                q=zero.union(h)
                for _ in range(7):
                    assert L(q)>0
                    q=q.intersection(q.mid()-H(q.mid())/L(q))
                return [p(q) for p in F]
            Y=at(B);M=at(D)
            R=rhs(Y,g.row())
            for j in (4,8):
                dq=-(Y[j+2]-2*Y[j])/(Y[3]-2*Y[1])
                for i in range(4):Y[j+i]+=R[i]*dq
            tight(M,Y)
            m=finish([Jet(v) for v in M],sc,gc,Jet(z.mid()))
            b=finish([Jet(*r) for r in zip(Y,Y[4:],Y[8:])],s,g,Z)
            return [a.v+d.t*(t-t.mid())+d.z*(z-z.mid()) for a,d in zip(m,b)]
        C=[p(h) for p in D];X=[p(h) for p in B]
    raise ArithmeticError('no strike')

def worker(args):
    i,side=args
    lo,hi=[((A(g)/A('.018')).root(3)-A('1.065'))/A('.095') for g in ('.0165','.01665')]
    z=(lo+(hi-lo)*i/32).union(lo+(hi-lo)*(i+1)/32)
    floor=A('2.61e-7' if side==1 else '5.02e-6')
    bounds=[]
    for j in range(30):
        l=A('-.0045')+A('.00002')*j
        t=l.union(l+A('.00002'))
        a,b=run(t,z,side)
        gap=-side*b-A('.00032')
        assert gap>floor,(side,i,j,gap)
        assert a+A('.0045')>A('.000429') and A('.023')-a>A('.0212')
        assert abs(a)+A('.000418')<abs(t)
        bounds.append(int((gap*10**12).lower().floor().unique_fmpz()))
    return min(bounds),i,bounds.index(min(bounds))
if __name__=='__main__':
    st=time.perf_counter()
    if '--negative' in sys.argv:
        z=((A(11)/12).root(3)-A('1.065'))/A('.095')
        gap=-run(A('-.0045'),z,1)[1]-A('.00032')
        print('corner',gap,flush=True)
        assert gap>A('.000012'),'negative control: excessive required clearance'
        sys.exit('unexpected')
    from multiprocessing import Pool
    with Pool(3) as pool:
        for side in [1,-1]:
            ans=pool.map(worker,[(i,side) for i in range(32)])
            print('side',side,'gamma [.0165,.01665] t [-.0045,-.0039] boxes',len(ans)*30,
                  'floor units 1e-12, z index, t index',min(ans),flush=True)
    print('PASS seconds',time.perf_counter()-st)

