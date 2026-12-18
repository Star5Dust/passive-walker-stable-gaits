"""Midpoint-radius multivariate jets (three parameters, total order D) and Taylor integration.
Each pair m[j], r[j] encloses the normalized derivative indexed by multi-index j.
Dot products add EPSC*sum|a||b| to the radius. At most 8*(K+2)<=176 terms give 176*1.12e-16<2e-14<EPSC."""
import os
for _v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[_v]="1"
import numpy as np
from numba import njit
EPSC=4e-14
def table(D,nv=3):
    idx=[]
    for d in range(D+1):
        for a in range(d,-1,-1):
            for b in range(d-a,-1,-1):
                idx.append((a,b,d-a-b))
    pos={t:i for i,t in enumerate(idx)}
    tr=[(i,j,pos[tuple(p+q for p,q in zip(u,v))]) for i,u in enumerate(idx) for j,v in enumerate(idx) if sum(u)+sum(v)<=D]
    return np.array(idx),np.array(tr,dtype=np.int64)
I1,T1=table(1); I2,T2=table(2); I3,T3=table(3)
K=18
@njit(cache=True)
def acc(A,i,B,j,w,T,cm,cr,cs):
    """(cm,cr,cs) += w*A[i]*B[j]"""
    am=A[0,i];ar=A[1,i];bm=B[0,j];br=B[1,j]
    for t in range(T.shape[0]):
        a=T[t,0];b=T[t,1];c=T[t,2]
        x=am[a]*w;rx=ar[a]*abs(w);y=bm[b];ry=br[b]
        p=x*y;q=abs(p)
        cm[c]+=p;cs[c]+=q;cr[c]+=abs(x)*ry+rx*(abs(y)+ry)
@njit(cache=True)
def fin(cm,cr,cs,w,O,k):
    for c in range(cm.shape[0]):
        O[0,k,c]=cm[c]*w
        O[1,k,c]=(cr[c]+EPSC*cs[c])*w*(1+1e-12)+1e-290
        cm[c]=0.;cr[c]=0.;cs[c]=0.
# Single jet operations, shape (2,n)
@njit(cache=True)
def jm(a,b,T):
    n=a.shape[1];o=np.zeros((2,n));s=np.zeros(n)
    for t in range(T.shape[0]):
        i=T[t,0];j=T[t,1];c=T[t,2];p=a[0,i]*b[0,j]
        o[0,c]+=p;s[c]+=abs(p);o[1,c]+=abs(a[0,i])*b[1,j]+a[1,i]*(abs(b[0,j])+b[1,j])
    for c in range(n): o[1,c]=(o[1,c]+EPSC*s[c])*(1+1e-12)+1e-290
    return o
@njit(cache=True)
def ja(a,b,w=1.0):
    n=a.shape[1];o=np.empty((2,n))
    for c in range(n):
        o[0,c]=a[0,c]+w*b[0,c];o[1,c]=(a[1,c]+abs(w)*b[1,c]+1e-15*(abs(a[0,c])+abs(w*b[0,c])))*(1+1e-12)+1e-290
    return o
@njit(cache=True)
def jc(a,c0):
    o=a.copy();o[0,0]=a[0,0]+c0;o[1,0]=(a[1,0]+1e-15*(abs(a[0,0])+abs(c0)))*(1+1e-12)+1e-290;return o
@njit(cache=True)
def js(a,w):
    o=np.empty(a.shape);
    for c in range(a.shape[1]): o[0,c]=a[0,c]*w;o[1,c]=(a[1,c]*abs(w)+1e-15*abs(o[0,c]))*(1+1e-12)+1e-290
    return o
@njit(cache=True)
def comp(a,fm,fr,D,T):
    """sum f_k d^k, d=a-a0"""
    n=a.shape[1];d=a.copy();d[0,0]=0.;d[1,0]=0.
    o=np.zeros((2,n));o[0,0]=fm[D];o[1,0]=fr[D]
    for k in range(D-1,-1,-1):
        o=jm(o,d,T);o[0,0]+=fm[k];o[1,0]+=fr[k]   # o[:,0] is zero with radius 1e-290
        o[1,0]+=1e-15*abs(fm[k])
    return o
@njit(cache=True)
def sc0(m):
    x2=m*m;s=0.;c=0.
    for k in range(14,0,-1):
        s=(1.+s)*(-x2/((2*k)*(2*k+1)));c=(1.+c)*(-x2/((2*k-1)*(2*k)))
    return m*(1.+s),1.+c        # For |m|<=1.8, truncation <1e-20 and rounding <2e-14
@njit(cache=True)
def sincos(a,D,T):
    m=a[0,0];r=a[1,0]
    if not (abs(m)<1.8): m=np.nan
    s,c=sc0(m);rs=r*min(1.,abs(c)+r+1e-13)+2e-14;rc=r*min(1.,abs(s)+r+1e-13)+2e-14
    fm=np.array([s,c,-s/2,-c/6]);fr=np.array([rs,rc,rs/2+1e-16,rc/6+1e-16])
    gm=np.array([c,-s,-c/2,s/6]);gr=np.array([rc,rs,rc/2+1e-16,rs/6+1e-16])
    return comp(a,fm,fr,D,T),comp(a,gm,gr,D,T)
@njit(cache=True)
def jinv(a,D,T):
    m=a[0,0];r=a[1,0]
    if not (abs(m)>r): m=np.nan
    i=1./m;ri=(r/(abs(m)*(abs(m)-r))+4e-16*abs(i))*(1+1e-12)
    fm=np.empty(4);fr=np.empty(4);fm[0]=i;fr[0]=ri
    for k in range(1,4):
        fm[k]=-fm[k-1]*i;fr[k]=(abs(fm[k-1])*ri+fr[k-1]*(abs(i)+ri)+1e-15*abs(fm[k]))*(1+1e-12)
    return comp(a,fm,fr,D,T)
@njit(cache=True)
def jsqrt(a,D,T):
    m=a[0,0];r=a[1,0]
    if not (m>r): m=np.nan
    q=np.sqrt(m);rq=(r/(q+np.sqrt(m-r))+1e-15*q)*(1+1e-12)
    i=1/m;ri=(r/(m*(m-r))+1e-15*i)*(1+1e-12)
    fm=np.empty(4);fr=np.empty(4);fm[0]=q;fr[0]=rq
    cc=(0.5,-0.25,-0.5)   # binom(1/2,k)/binom(1/2,k-1)
    for k in range(1,4):
        w=cc[k-1];fm[k]=w*fm[k-1]*i;fr[k]=(abs(w)*(abs(fm[k-1])*ri+fr[k-1]*(i+ri))+1e-15*abs(fm[k]))*(1+1e-12)
    return comp(a,fm,fr,D,T)
# Time Taylor coefficients
@njit(cache=True)
def coefs(X,gam,D,T,KK,out):
    """X: (4,2,n) = th,om,ph,ps. out: (4,2,KK+2,n)"""
    n=X.shape[2]
    S=np.zeros((2,KK+2,n));C=np.zeros((2,KK+2,n));sf=np.zeros((2,KK+2,n));cf=np.zeros((2,KK+2,n))
    o2=np.zeros((2,KK+2,n));W=np.zeros((2,KK+2,n));dt=np.zeros((2,KK+2,n));dp=np.zeros((2,KK+2,n))
    a,b=sincos(ja(X[0],gam,-1.),D,T);S[:,0]=a;C[:,0]=b
    a,b=sincos(X[2].copy(),D,T);sf[:,0]=a;cf[:,0]=b
    for v in range(4): out[v,:,0]=X[v]
    cm=np.zeros(n);cr=np.zeros(n);cs=np.zeros(n);pr=np.zeros((2,1,n))
    th=out[0];om=out[1];ph=out[2];ps=out[3]
    for k in range(KK+1):
        for i in range(k+1): acc(om,i,om,k-i,1.,T,cm,cr,cs)
        fin(cm,cr,cs,1.,o2,k)
        for c in range(n):
            W[0,k,c]=o2[0,k,c]-C[0,k,c];W[1,k,c]=(o2[1,k,c]+C[1,k,c]+1e-15*(abs(o2[0,k,c])+abs(C[0,k,c])))*(1+1e-12)
        for i in range(k+1): acc(W,i,sf,k-i,1.,T,cm,cr,cs)
        fin(cm,cr,cs,1.,pr,0)
        w=1./(k+1)
        for c in range(n):
            th[0,k+1,c]=om[0,k,c]*w;th[1,k+1,c]=(om[1,k,c]*w+1e-15*abs(th[0,k+1,c]))*(1+1e-12)
            om[0,k+1,c]=S[0,k,c]*w;om[1,k+1,c]=(S[1,k,c]*w+1e-15*abs(om[0,k+1,c]))*(1+1e-12)
            ph[0,k+1,c]=ps[0,k,c]*w;ph[1,k+1,c]=(ps[1,k,c]*w+1e-15*abs(ph[0,k+1,c]))*(1+1e-12)
            ps[0,k+1,c]=(S[0,k,c]+pr[0,0,c])*w
            ps[1,k+1,c]=((S[1,k,c]+pr[1,0,c])*w+1e-15*w*(abs(S[0,k,c])+abs(pr[0,0,c])))*(1+1e-12)
        # Here dt[k]=(k+1)th[k+1]=om[k], dp[k]=ps[k]
        for i in range(k+1): acc(om,i,C,k-i,1.,T,cm,cr,cs)
        fin(cm,cr,cs,w,S,k+1)
        for i in range(k+1): acc(om,i,S,k-i,-1.,T,cm,cr,cs)
        fin(cm,cr,cs,w,C,k+1)
        for i in range(k+1): acc(ps,i,cf,k-i,1.,T,cm,cr,cs)
        fin(cm,cr,cs,w,sf,k+1)
        for i in range(k+1): acc(ps,i,sf,k-i,-1.,T,cm,cr,cs)
        fin(cm,cr,cs,w,cf,k+1)

@njit(cache=True)
def picard(X,gam,h,D,T):
    """Return an a priori flow enclosure B on [0,h] with parameter derivatives and success flag."""
    n=X.shape[2];B=X.copy();R=np.empty((4,2,n))
    infl=0.
    for it in range(40):
        s,c=sincos(ja(B[0],gam,-1.),D,T);sp,cp=sincos(B[2].copy(),D,T)
        F3=ja(s,jm(ja(jm(B[1],B[1],T),c,-1.),sp,T))
        F=(B[1].copy(),s,B[3].copy(),F3)
        ok=True
        for v in range(4):
            f=F[v]
            for j in range(n):
                # X+[0,h]f has center X.m+h/2 f.m and radius X.r+h/2|f.m|+h f.r
                m=X[v,0,j]+0.5*h*f[0,j];r=(X[v,1,j]+0.5*h*abs(f[0,j])+h*f[1,j]+4e-15*(abs(X[v,0,j])+abs(h*f[0,j])))*(1+1e-12)+1e-290
                if not (abs(m-B[v,0,j])+r<=B[v,1,j]): ok=False
                R[v,0,j]=m;R[v,1,j]=r
        if ok: return B,True
        for v in range(4):
            for j in range(n):
                B[v,0,j]=R[v,0,j];B[v,1,j]=R[v,1,j]*1.1+1e-9
        if not np.isfinite(B).all(): return B,False
    return B,False
@njit(cache=True)
def horner(cf,tau,T):
    """sum_k cf[:,k,:] tau^k for a jet tau of shape (2,n)."""
    KK=cf.shape[1]-1;o=cf[:,KK].copy()
    for k in range(KK-1,-1,-1): o=ja(jm(o,tau,T),cf[:,k])
    return o
@njit(cache=True)
def hval(cf,t,r):
    """Value only at tau=t+/-r. Re-expand the first three terms around t."""
    KK=cf.shape[1]-1;m=cf[0,KK,0];e=0.;at=abs(t)+r
    # P(t) and a bound on |P'|
    dm=0.;de=0.
    for k in range(KK-1,-1,-1):
        de=de*abs(t)+e+1e-15*(abs(m)+abs(dm*t));dm=dm*t+m
        e=e*abs(t)+1e-15*(abs(cf[0,k,0])+abs(m*t));m=m*t+cf[0,k,0]
    d2=0.
    for k in range(KK,1,-1): d2=d2*at+k*(k-1)*(abs(cf[0,k,0])+cf[1,k,0])
    # Quadratic term and variation of coefficient radii for |tau|<=at
    ee=0.
    for k in range(KK,0,-1): ee=(ee+cf[1,k,0])*at
    return m,(ee+cf[1,0,0]+e+abs(dm)*r+0.5*d2*r*r+de*r+1e-15)*(1+1e-12)
def tighttab(D,nv=3):
    """(alpha, alpha+beta, binom, b1,b2,b3) , 1<=|beta|<=D-|alpha|"""
    from math import comb
    idx,_=table(D);pos={tuple(t):i for i,t in enumerate(idx.tolist())};o=[]
    for a in pos:
        for b in pos:
            if sum(b)>=1 and sum(a)+sum(b)<=D:
                c=tuple(p+q for p,q in zip(a,b));o.append((pos[a],pos[c],comb(c[0],a[0])*comb(c[1],a[1])*comb(c[2],a[2]),*b,1 if sum(c)==D else 0))
    return np.array(o,dtype=np.int64)
M1=tighttab(1);M2=tighttab(2);M3=tighttab(3)
@njit(cache=True)
def tight(c,b,w,M):
    """Intersect low orders of b with Taylor bounds from c in place. Both shapes are (2,n)."""
    n=b.shape[1];R=np.zeros(n)
    for q in range(M.shape[0]):
        a=M[q,0];g=M[q,1]
        u=(abs(b[0,g])+b[1,g]) if M[q,6] else (abs(c[0,g])+c[1,g])
        R[a]+=u*M[q,2]*w[0]**M[q,3]*w[1]**M[q,4]*w[2]**M[q,5]*(1+1e-14)
    for a in range(M[:,0].max()+1):      # Keep the highest order unchanged
        r=(R[a]+c[1,a])*(1+1e-12)+1e-290
        if r<b[1,a]:
            lo=max(c[0,a]-r,b[0,a]-b[1,a]);hi=min(c[0,a]+r,b[0,a]+b[1,a])
            if lo<=hi: b[0,a]=.5*(lo+hi);b[1,a]=(.5*(hi-lo))*(1+1e-12)+4e-16*(abs(lo)+abs(hi))
            else: b[0,a]=c[0,a];b[1,a]=r
@njit(cache=True)
def run(X0,gams,D,T,KK,h0,tmax,rem,wb,M):
    """Integrate between strikes. Return state jets (4,2,n), elapsed time and status.
    Codes 0 success, 1 enclosure failed, 2 timeout, 3 uncertain crossing. rem=False omits remainders for floating-point work."""
    ns=X0.shape[0];n=X0.shape[3];X=X0.copy();t=0.;h=h0;L=ns-1   # Group zero is the center, group L the full box
    cfs=np.zeros((ns,4,2,KK+2,n));cB=np.zeros((4,2,KK+2,n));gs=np.zeros((ns,2,KK+2,n));gd=np.zeros((2,KK+2,n))
    BB=np.zeros((ns,4,2,n));YY=np.zeros((ns,4,2,n))
    phase=0   # 0 liftoff at g(0)=0, 1 previously positive or decreasing, 2 negative at step start
    fails=0;one=np.zeros((2,n))
    while t<tmax:
        if rem:
            ok=True
            for e in range(ns):
                B,k_=picard(X[e],gams[e],h,D,T);BB[e]=B;ok=ok and k_
            if not ok:
                h*=0.5;fails+=1
                if fails>12: return X,t,1
                continue
        for e in range(ns):
            cf=cfs[e];g=gs[e]
            coefs(X[e],gams[e],D,T,KK,cf)
            if rem:
                coefs(BB[e],gams[e],D,T,KK,cB);cf[:,:,KK+1,:]=cB[:,:,KK+1,:]
            if e==1:
                for k in range(KK+1):
                    for v in range(4): tight(cfs[0,v,:,k],cf[v,:,k],wb,M)
            for k in range(KK+2):
              for j in range(n):
                  g[0,k,j]=cf[2,0,k,j]-2*cf[0,0,k,j];g[1,k,j]=(cf[2,1,k,j]+2*cf[0,1,k,j]+1e-15*(abs(cf[2,0,k,j])+2*abs(cf[0,0,k,j])))*(1+1e-12)
            if e==1:
                for k in range(KK+1): tight(gs[0,:,k],g[:,k],wb,M)
        for k in range(KK+1):
            for j in range(n): gd[0,k,j]=g[0,k+1,j]*(k+1);gd[1,k,j]=g[1,k+1,j]*(k+1)*(1+1e-12)+1e-15*abs(gd[0,k,j])
        gd[:,KK+1]=0.
        NS=24;dh=h/NS
        ge,gr=hval(g,h,0.)
        cross=phase==2 and ge-gr>0
        if phase==2 and not cross and ge+gr>=0:
            # Vary the step slightly if its endpoint straddles zero
            fails+=1
            if fails>14: return X,t,3
            h*= 1.25 if (fails%2==1 and h<0.6) else 0.55
            continue
        # Subinterval tests
        a=-1.;b=-1.;bad=False;ini=phase==0   # Positive derivative throughout since the exact initial zero
        for q in range(NS):
            tm=(q+0.5)*dh;tr=0.5*dh*(1+1e-9)
            v,vr=hval(g,tm,tr)
            if ini and v-vr>0: ini=False
            if v+vr<0:
                if a>=0: bad=True
                continue
            if v-vr>0:
                if cross:
                    if a<0: bad=True
                    break
                continue
            d,dr=hval(gd,tm,tr)
            if d+dr<0: 
                if a>=0: bad=True
                continue
            if ini and d-dr>0: continue
            if cross and d-dr>0:
                if a<0: a=max(tm-tr,0.)
                b=tm+tr
                continue
            bad=True;break
        if cross and a<0: bad=True
        if bad:
            fails+=1
            if fails>14: return X,t,3
            h*=0.55;continue
        if cross:
            a0=a;b0=b
            for e in range(ns):
             cf=cfs[e];g=gs[e];a=a0;b=b0
             for k in range(KK+1):
                for j in range(n): gd[0,k,j]=g[0,k+1,j]*(k+1);gd[1,k,j]=g[1,k+1,j]*(k+1)*(1+1e-12)+1e-15*abs(gd[0,k,j])
             if True:
                # Recheck positivity of the derivative over [a,b] before Newton
                a=max(a,0.);tm=0.5*(a+b);tr=0.5*(b-a)*(1+1e-9)+1e-15
                for it in range(6):
                    d,dr=hval(gd,tm,tr)
                    if not d-dr>0: return X,t,3
                    v,vr=hval(g,tm,0.)
                    q=-v/d;qr=(vr/(d-dr)+abs(v)*dr/(abs(d)*(d-dr))+1e-15*(abs(q)+abs(tm)))*(1+1e-12)
                    lo=max(tm-tr,tm+q-qr);hi=min(tm+tr,tm+q+qr)
                    if not lo<=hi: return X,t,3
                    tm=0.5*(lo+hi);tr=(0.5*(hi-lo))*(1+1e-9)+2e-16
                # Expand at tau0=tm+/-tr
                t0=np.zeros((2,n));t0[0,0]=tm;t0[1,0]=tr
                b_=np.zeros((4,D+1,2,n));w=cf.copy()
                for v in range(4):
                    for j in range(D+1):
                        # Derivative of order j divided by j!, coefficient C(k,j) c_k tau^(k-j)
                        o=np.zeros((2,n))
                        for k in range(KK+1,j-1,-1):
                            bi=1.
                            for q in range(j): bi=bi*(k-q)/(q+1)
                            bi=np.round(bi)
                            o=ja(jm(o,t0,T),js(cf[v,:,k],bi))
                        b_[v,j]=o
                gb=np.zeros((D+1,2,n))
                for j in range(D+1): gb[j]=ja(b_[2,j],b_[0,j],-2.)
                p=np.zeros((2,n));p[:,0]=gb[1][:,0]
                ip=jinv(p,D,T);g1=gb[1].copy();g1[:,0]=0.;g0=gb[0].copy();g0[:,0]=0.
                d_=np.zeros((2,n))
                for it in range(D+1):
                    s=ja(g0,jm(g1,d_,T));pw=d_
                    for j in range(2,D+1):
                        pw=jm(pw,d_,T);s=ja(s,jm(gb[j],pw,T))
                    d_=js(jm(s,ip,T),-1.);d_[:,0]=0.
                Y=np.zeros((4,2,n))
                for v in range(4):
                    o=b_[v,D].copy()
                    for j in range(D-1,-1,-1): o=ja(jm(o,d_,T),b_[v,j])
                    Y[v]=o
                YY[e]=Y
            return YY,t+tm,0
        # Advance
        one[:]=0.;one[0,0]=h
        for e in range(ns):
            for v in range(4): X[e,v]=horner(cfs[e,v],one,T)
            if e==1:
                for v in range(4): tight(X[0,v],X[1,v],wb,M)
        if ge+gr<0: phase=2
        elif phase==0: phase=1
        t+=h;h=h0;fails=0
    return X,t,2
