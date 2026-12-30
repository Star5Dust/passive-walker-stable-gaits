from cellmap import *
@njit(cache=True)
def tightB(c,b,w,M):
    """Intersect low orders of b with Taylor bounds from c in place. Both shapes are (2,n)."""
    bad_count=0; n=b.shape[1];R=np.zeros(n)
    for q in range(M.shape[0]):
        a=M[q,0];g=M[q,1]
        u=(abs(b[0,g])+b[1,g]) if M[q,6] else (abs(c[0,g])+c[1,g])
        R[a]+=u*M[q,2]*w[0]**M[q,3]*w[1]**M[q,4]*w[2]**M[q,5]*(1+1e-14)
    for a in range(M[:,0].max()+1):      # Keep the highest order unchanged
        r=(R[a]+c[1,a])*(1+1e-12)+1e-290
        if r<b[1,a]:
            lo=max(c[0,a]-r,b[0,a]-b[1,a]);hi=min(c[0,a]+r,b[0,a]+b[1,a])
            if lo<=hi: b[0,a]=.5*(lo+hi);b[1,a]=(.5*(hi-lo))*(1+1e-12)+4e-16*(abs(lo)+abs(hi))
            else: bad_count+=1; b[0,a]=c[0,a];b[1,a]=r
        else:
            lo=max(np.nextafter(c[0,a]-r,-np.inf),np.nextafter(b[0,a]-b[1,a],-np.inf))
            hi=min(np.nextafter(c[0,a]+r,np.inf),np.nextafter(b[0,a]+b[1,a],np.inf))
            if lo>hi: bad_count+=1
    return bad_count

@njit(cache=True)
def runB(X0,gams,D,T,KK,h0,tmax,rem,wb,M):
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
                    for v in range(4): assert tightB(cfs[0,v,:,k],cf[v,:,k],wb,M)==0,"tightB disjoint"
            for k in range(KK+2):
              for j in range(n):
                  g[0,k,j]=cf[2,0,k,j]-2*cf[0,0,k,j];g[1,k,j]=(cf[2,1,k,j]+2*cf[0,1,k,j]+1e-15*(abs(cf[2,0,k,j])+2*abs(cf[0,0,k,j])))*(1+1e-12)
            if e==1:
                for k in range(KK+1): assert tightB(gs[0,:,k],g[:,k],wb,M)==0,"tightB disjoint"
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
                    if not 0.<=tm<=h: return X,t,4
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
                for v in range(4): assert tightB(X[0,v],X[1,v],wb,M)==0,"tightB disjoint"
        if ge+gr<0: phase=2
        elif phase==0: phase=1
        t+=h;h=h0;fails=0
    return X,t,2
@njit(cache=True)
def cellB(x,r,z,wx,wr,wz,D,T,M,J):
    """J holds image center (0:2), central matrix (2:6), remainder radii (6:8), determinant modulus bounds (8:10), t and clipped u (10:14), image intervals (14:18)."""
    p=np.array([x,r,z]);w=np.array([wx,wr,wz]);n=(4,10,20)[D-1]
    J[:]=np.nan
    X=np.empty((2,4,2,n));ga=np.empty((2,2,n));ss=np.empty((2,2,n));zz=np.empty((2,2,n));Q=np.empty((2,2,2,n))
    for e in range(2):
        a=var(0,x,wx*e,n);b=var(1,r,wr*e,n);zj=var(2,z,wz*e,n);s,g=sgam(zj,T);zz[e]=zj;ss[e]=s;ga[e]=g;X[e]=start(a,b,s,g,D,T)
    for v in range(4): assert tightB(X[0,v],X[1,v],w,M)==0,"tightB disjoint"
    Y,t,c=runB(X,ga,D,T,KF,HF,14.,True,w,M)
    if c: return c
    for v in range(4): assert tightB(Y[0,v],Y[1,v],w,M)==0,"tightB disjoint"
    tt=np.empty((2,2,n));
    for e in range(2):
        a,b=finish(Y[e],ss[e],ga[e],D,T);Q[e,0]=a;Q[e,1]=b
        if e==1:
            for v in range(2): assert tightB(Q[0,v],Q[1,v],w,M)==0,"tightB disjoint"
        tt[e]=ja(Q[e,0],poly(A_,zz[e],T),-1.)
    assert tightB(tt[0],tt[1],w,M)==0,"tightB disjoint"
    # Choose branches from t over the box, evaluate each at center and box, then tighten
    lo=1e9;hi=-1e9;tb=tt[1]
    o1,use=clipu(tb,Q[1,1],zz[1],D,T)
    for q in range(3):
        if not use[q]: continue
        base=ja(Q[0,1],poly(H_,zz[0],T),-1.)
        if q==0: v=tt[0].copy()
        else:
            v=np.zeros((2,n));v[0,0]=ILO if q==1 else IHI
        o0=ja(base,curve(v,zz[0],D,T));ob=o1[q].copy();assert tightB(o0,ob,w,M)==0,"tightB disjoint"
        lo=min(lo,ob[0,0]-ob[1,0]);hi=max(hi,ob[0,0]+ob[1,0])
        if not (ob[1,0]<1e6): return 5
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
    for k in range(6):
        v=(0,1,0,0,1,1)[k]; j=(0,0,1,2,1,2)[k]
        J[18+2*k]=B[v,0,j]; J[19+2*k]=B[v,1,j]
    if not np.isfinite(J).all():
        J[:]=np.nan
        return 6
    return 0
