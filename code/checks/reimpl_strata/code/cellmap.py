"""Enclose each (x,r) cell over a z slab. Return 18 values per cell."""
from fl import *
@njit(cache=True)
def clipu(t,r,z,D,T):
    """Bound u with v clipped to I. Return possible smooth and clipped branches for jets t,r."""
    n=t.shape[1];lo=t[0,0]-t[1,0];hi=t[0,0]+t[1,0]
    base=ja(r,poly(H_,z,T),-1.);out=np.zeros((3,2,n));use=np.zeros(3,np.bool_)
    if hi>=ILO-1e-12 and lo<=IHI+1e-12: out[0]=ja(base,curve(t,z,D,T));use[0]=True
    for q in range(2):
        if (q==0 and lo<=ILO+1e-12) or (q==1 and hi>=IHI-1e-12):
            v=np.zeros((2,n));v[0,0]=ILO if q==0 else IHI;out[1+q]=ja(base,curve(v,z,D,T));use[1+q]=True
    return out,use
@njit(cache=True)
def cell(x,r,z,wx,wr,wz,D,T,M,J):
    """J holds image center (0:2), central matrix (2:6), remainder radii (6:8), determinant modulus bounds (8:10), t and clipped u (10:14), image intervals (14:18)."""
    p=np.array([x,r,z]);w=np.array([wx,wr,wz]);n=(4,10,20)[D-1]
    J[:]=np.nan
    X=np.empty((2,4,2,n));ga=np.empty((2,2,n));ss=np.empty((2,2,n));zz=np.empty((2,2,n));Q=np.empty((2,2,2,n))
    for e in range(2):
        a=var(0,x,wx*e,n);b=var(1,r,wr*e,n);zj=var(2,z,wz*e,n);s,g=sgam(zj,T);zz[e]=zj;ss[e]=s;ga[e]=g;X[e]=start(a,b,s,g,D,T)
    for v in range(4): tight(X[0,v],X[1,v],w,M)
    Y,t,c=run(X,ga,D,T,KF,HF,14.,True,w,M)
    if c: return False
    for v in range(4): tight(Y[0,v],Y[1,v],w,M)
    tt=np.empty((2,2,n));
    for e in range(2):
        a,b=finish(Y[e],ss[e],ga[e],D,T);Q[e,0]=a;Q[e,1]=b
        if e==1:
            for v in range(2): tight(Q[0,v],Q[1,v],w,M)
        tt[e]=ja(Q[e,0],poly(A_,zz[e],T),-1.)
    tight(tt[0],tt[1],w,M)
    # Choose branches from t over the box, evaluate each at center and box, then tighten
    lo=1e9;hi=-1e9;tb=tt[1]
    o1,use=clipu(tb,Q[1,1],zz[1],D,T)
    for q in range(3):
        if not use[q]: continue
        base=ja(Q[0,1],poly(H_,zz[0],T),-1.)
        if q==0: v=tt[0].copy()
        else:
            v=np.zeros((2,n));v[0,0]=ILO if q==1 else IHI
        o0=ja(base,curve(v,zz[0],D,T));ob=o1[q].copy();tight(o0,ob,w,M)
        lo=min(lo,ob[0,0]-ob[1,0]);hi=max(hi,ob[0,0]+ob[1,0])
        if not (ob[1,0]<1e6): return False
    B=Q[1]
    J[0]=Q[0,0,0,0];J[1]=Q[0,1,0,0];J[2]=Q[0,0,0,1];J[3]=Q[0,0,0,2];J[4]=Q[0,1,0,1];J[5]=Q[0,1,0,2]
    for v in range(2):
        # Remainder beyond the affine part in (x,r)
        rr=Q[0,v,1,0]+Q[0,v,1,1]*wx+Q[0,v,1,2]*wr+(abs(Q[0,v,0,3])+Q[0,v,1,3])*wz
        for j in range(4,10):
            C=B if D==2 else Q[0]
            i1,i2=((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))[j-4];rr+=(abs(C[v,0,j])+C[v,1,j])*w[i1]*w[i2]
        if D==3:
            E=((0,0,0),(0,0,1),(0,0,2),(0,1,1),(0,1,2),(0,2,2),(1,1,1),(1,1,2),(1,2,2),(2,2,2))
            for j in range(10,20): rr+=(abs(B[v,0,j])+B[v,1,j])*w[E[j-10][0]]*w[E[j-10][1]]*w[E[j-10][2]]
        J[6+v]=rr*(1+1e-12)+1e-15
        J[14+2*v]=B[v,0,0]-B[v,1,0];J[15+2*v]=B[v,0,0]+B[v,1,0]
    # Determinant jet by interval products
    xx0=B[0,0,1];xx1=B[0,1,1];xr0=B[0,0,2];xr1=B[0,1,2];rx0=B[1,0,1];rx1=B[1,1,1];r0=B[1,0,2];r1=B[1,1,2]
    m=xx0*r0-xr0*rx0;e=abs(xx0)*r1+xx1*(abs(r0)+r1)+abs(xr0)*rx1+xr1*(abs(rx0)+rx1)+1e-14*(abs(xx0*r0)+abs(xr0*rx0)+1e-3)
    J[8]=m-e;J[9]=m+e
    J[10]=tb[0,0]-tb[1,0];J[11]=tb[0,0]+tb[1,0];J[12]=lo;J[13]=hi
    return True
@njit(cache=True)
def cells(C,wx,wr,z,wz,D,T,M):
    o=np.empty((len(C),18))
    for i in range(len(C)): cell(C[i,0],C[i,1],z,wx,wr,wz,D,T,M,o[i])
    return o
