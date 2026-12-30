from rj import *
def _o(D): return {1:T1,2:T2,3:T3}[D]
@njit(cache=True)
def poly(c,x,T):
    n=x.shape[1];o=np.zeros((2,n))
    for k in range(len(c)-1,-1,-1):
        o=jm(o,x,T);o[0,0]+=c[k];o[1,0]+=2e-15*(abs(o[0,0])+abs(c[k]))   # Include rounding of decimal constants
    return o
@njit(cache=True)
def var(i,m,r,n):
    o=np.zeros((2,n));o[0,0]=m;o[1,0]=r;o[0,1+i]=1.;return o
A_=(.2507425,-.0006493,-.0000267);H_=(.04024655,-.0010749,-.0000474)
F_=(.54747,-.06766,.01353,-.00742,.00352);G_=(10.45,-3.45,1.55,-.55);K_=(24.,-6.5,2.5)
ILO=-.0045;IHI=.023;ee=.00032;dd=.0016
@njit(cache=True)
def sgam(z,T):
    s=jc(js(z,0.095),1.065);s[1,0]+=2e-16
    g=js(jm(jm(s,s,T),s,T),0.018);return s,g
@njit(cache=True)
def curve(v,z,D,T):
    """f v - g v^2/(1+k v)"""
    f=poly(F_,z,T);g=poly(G_,z,T);k=poly(K_,z,T)
    den=jinv(jc(jm(k,v,T),1.),D,T)
    return jm(v,ja(f,jm(jm(g,v,T),den,T),-1.),T)
@njit(cache=True)
def start(x,r,s,gam,D,T):
    th=jm(x,s,T);S,C=sincos(ja(th,gam,-1.),D,T)
    w2=js(ja(jm(r,jm(th,th,T),T),jc(js(C,-1.),1.)),2.)
    om=js(jsqrt(w2,D,T),-1.)
    S2,C2=sincos(js(th,2.),D,T)
    X=np.empty((4,2,x.shape[1]))
    X[0]=th;X[1]=om;X[2]=js(th,2.);X[3]=jm(jc(js(C2,-1.),1.),om,T)
    return X
@njit(cache=True)
def finish(Y,s,gam,D,T):
    th=js(Y[0],-1.);S2,C2=sincos(js(th,2.),D,T);om=jm(C2,Y[1],T)
    S,C=sincos(ja(th,gam,-1.),D,T)
    i=jinv(th,D,T)
    r=jm(jc(ja(js(jm(om,om,T),.5),C),-1.),jm(i,i,T),T)
    return jm(th,jinv(s,D,T),T),r
KF=16;HF=0.35
@njit(cache=True)
def tostrip(x,r,z,D,T):
    """t=x-A, u=r-H+f t-g t^2/(1+k t) without clipping."""
    t=ja(x,poly(A_,z,T),-1.);return t,ja(ja(r,poly(H_,z,T),-1.),curve(t,z,D,T))
@njit(cache=True)
def fromstrip(t,u,z,D,T):
    return ja(t,poly(A_,z,T)),ja(ja(u,poly(H_,z,T)),curve(t,z,D,T),-1.)
@njit(cache=True)
def core(p,w,strip,D,T,M,rem,h,KK):
    """Center p=(p0,p1,z), half-width w. Zero widths and rem=False evaluate the center only. strip selects (t,u) input and output. Return jets (2,2,n) and status."""
    n=(4,10,20)[D-1];box=w[0]+w[1]+w[2]>0;ns=2 if box else 1
    X=np.empty((ns,4,2,n));ga=np.empty((ns,2,n));ss=np.empty((ns,2,n));zz=np.empty((ns,2,n));O=np.empty((ns,2,2,n))
    for e in range(ns):
        a=var(0,p[0],w[0]*e,n);b=var(1,p[1],w[1]*e,n);z=var(2,p[2],w[2]*e,n)
        if strip: a,b=fromstrip(a,b,z,D,T)
        s,g=sgam(z,T);zz[e]=z;ss[e]=s;ga[e]=g;X[e]=start(a,b,s,g,D,T)
    if box:
        for v in range(4): tight(X[0,v],X[1,v],w,M)
    Y,t,c=run(X,ga,D,T,KK,h,14.,rem,w,M)
    if c: return O[0]*np.nan,c
    Q=np.empty((2,2,n))
    for e in range(ns):
        if e==1:
            for v in range(4): tight(Y[0,v],Y[1,v],w,M)
        a,b=finish(Y[e],ss[e],ga[e],D,T)
        if e==0: Q[0]=a;Q[1]=b
        else: tight(Q[0],a,w,M);tight(Q[1],b,w,M)
        if strip: a,b=tostrip(a,b,zz[e],D,T)
        O[e,0]=a;O[e,1]=b
    if box:
        for v in range(2): tight(O[0,v],O[1,v],w,M)
    return O[ns-1],0
def Pbox(p,w,strip=True,D=2,rem=True,h=HF,KK=KF):
    return core(np.array(p,float),np.array(w,float),strip,D,(T1,T2,T3)[D-1],(M1,M2,M3)[D-1],rem,h,KK)
def zof(g): return ((g/.018)**(1/3)-1.065)/.095
