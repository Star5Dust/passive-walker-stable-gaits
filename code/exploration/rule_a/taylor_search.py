"""Method A: double-precision Taylor integrator (order 24, step 0.1) and multiple shooting on four points; grid search for the orbits with word 0001."""
import numpy as np, json, time
from numba import njit
G=0.028; S=(G/0.018)**(1/3); N=24; H=0.1; RS=0.05
@njit(cache=True)
def coef(y,g,N):
    th=np.zeros(N+2);ph=np.zeros(N+2);s=np.zeros(N+1);c=np.zeros(N+1);sp=np.zeros(N+1);cp=np.zeros(N+1);w=np.zeros(N+1)
    th[0]=y[0];th[1]=y[1];ph[0]=y[2];ph[1]=y[3]
    for k in range(N):
        if k==0:
            s[0]=np.sin(y[0]-g);c[0]=np.cos(y[0]-g);sp[0]=np.sin(y[2]);cp[0]=np.cos(y[2])
        else:
            a=b=d=e=0.
            for j in range(1,k+1):
                a+=j*th[j]*c[k-j];b-=j*th[j]*s[k-j];d+=j*ph[j]*cp[k-j];e-=j*ph[j]*sp[k-j]
            s[k]=a/k;c[k]=b/k;sp[k]=d/k;cp[k]=e/k
        q=0.
        for j in range(k+1): q+=(j+1)*th[j+1]*(k-j+1)*th[k-j+1]
        w[k]=q-c[k]
        q=0.
        for j in range(k+1): q+=w[j]*sp[k-j]
        th[k+2]=s[k]/((k+1)*(k+2)); ph[k+2]=(s[k]+q)/((k+1)*(k+2))
    return th,ph
@njit(cache=True)
def pv(a,t):
    r=0.;d=0.
    for k in range(len(a)-1,-1,-1): d=d*t+r; r=r*t+a[k]
    return r,d
@njit(cache=True)
def step(x,r,g,s,N,H,zs):
    """Return xn, rn, T, number of zeros; zs[i]=(t,h',theta). Each integration step is split into 5 parts to find sign changes of h."""
    th0=s*x; q=2*(r*th0*th0+1-np.cos(th0-g))
    if not(q>0) or not(th0>0): return np.nan,np.nan,np.nan,0
    v=-np.sqrt(q); y=np.array([th0,v,2*th0,(1-np.cos(2*th0))*v]); t=0.;n=0
    hp=1.  # h'(0)>0, hence h>0 just after t=0
    for i in range(int(12/H)):
        a,b=coef(y,g,N); h=b-2*a
        for j in range(1,6):
            z1=H*j/5; v1=pv(h,z1)[0]
            if (v1>0)!=(hp>0):
                lo=H*(j-1)/5;hi=z1
                for _ in range(60):
                    m=.5*(lo+hi)
                    if (pv(h,m)[0]>0)==(hp>0): lo=m
                    else: hi=m
                m=.5*(lo+hi)
                for _ in range(2):
                    f,d=pv(h,m); m-=f/d
                f,d=pv(h,m); tt,om=pv(a,m)
                if n<len(zs): zs[n,0]=t+m;zs[n,1]=d;zs[n,2]=tt
                n+=1
                if d>0:
                    # use the reset formula directly
                    thn=-tt; omn=np.cos(2*tt)*om
                    if not(thn>0) or not(omn<0): return np.nan,np.nan,t+m,n
                    return thn/s,(0.5*omn*omn+np.cos(thn-g)-1)/thn**2,t+m,n
            hp=v1
        p0,p1=pv(a,H);q0,q1=pv(b,H); y=np.array([p0,p1,q0,q1]); t+=H
        if abs(p0)>2 or abs(p1)>5: break
    return np.nan,np.nan,np.nan,n
@njit(cache=True)
def F(W,g,s,N,H):
    z=np.zeros((8,3));m=len(W);f=np.zeros(2*m)
    for i in range(m):
        a,b,_,_=step(W[i,0],W[i,1],g,s,N,H,z); j=(i+1)%m
        f[2*i]=a-W[j,0];f[2*i+1]=b-W[j,1]
    return f
@njit(cache=True)
def newton(W,g,s,N,H,itmax):
    m=len(W);z=np.zeros((8,3));W=W.copy();f=F(W,g,s,N,H);e=1e-6;last=1e9
    for it in range(itmax):
        nf=np.max(np.abs(f))
        if not np.isfinite(nf): return W,1e9
        if nf<1e-13 and it>2: break
        J=np.zeros((2*m,2*m))
        for i in range(m):
            j=(i+1)%m; J[2*i,2*j]-=1;J[2*i+1,2*j+1]-=1
            for k in range(2):
                p=W[i].copy();p[k]+=e;q=W[i].copy();q[k]-=e
                a=step(p[0],p[1],g,s,N,H,z);b=step(q[0],q[1],g,s,N,H,z)
                J[2*i,2*i+k]+=(a[0]-b[0])/(2*e);J[2*i+1,2*i+k]+=(a[1]-b[1])/(2*e)
        if not np.all(np.isfinite(J)) or abs(np.linalg.det(J))<1e-14: return W,1e9
        d=np.linalg.solve(J,f).reshape(m,2); lam=1.; ok=False
        for _ in range(8):
            V=W-lam*d; fn=F(V,g,s,N,H); nn=np.max(np.abs(fn))
            if np.isfinite(nn) and (nn<nf or nn<1e-13): ok=True;break
            lam/=2
        if not ok: break
        W=V;f=fn
    return W,np.max(np.abs(f))
def main():
    t0=time.time();z=np.zeros((8,3)); found=[];hit=[];allq={}
    def tryit(W,tag):
        W,e=newton(W,G,S,N,H,25)
        if e>1e-11: return 0
        inR=np.all((W[:,0]>=.19)&(W[:,0]<=.32)&(W[:,1]>=.016)&(W[:,1]<=.109))
        w=''.join('1' if r>=RS else '0' for r in W[:,1])
        k=min(range(4),key=lambda i:w[i:]+w[:i]); W=np.roll(W,-k,0);w=w[k:]+w[:k]
        # choose a fixed representative of the cyclic shifts (ordered by x)
        cand=[np.roll(W,-i,0) for i in range(4) if w[i:]+w[:i]==w]; W=min(cand,key=lambda V:tuple(np.round(V[0],9)))
        key=(w,bool(inR))
        L=allq.setdefault(key,[])
        for o in L:
            if np.max(abs(o[0]-W))<1e-7: o[1]+=1;o[2].add(tag);return 1
        L.append([W,1,{tag}]);return 1
    nx,nr=60,60;conv=tot=0
    for x in np.linspace(.19,.32,nx):
        for r in np.linspace(.016,.109,nr):
            W=np.zeros((4,2));W[0]=x,r;ok=True
            for i in range(3):
                a,b,_,_=step(W[i,0],W[i,1],G,S,N,H,z)
                if not np.isfinite(a+b): ok=False;break
                W[i+1]=min(max(a,.19),.32),min(max(b,.016),.109)
            if ok: tot+=1;conv+=tryit(W,'grid')
    print('grid: seeds',tot,'converged',conv,'time',time.time()-t0)
    rng=np.random.default_rng(1);conv=0;M=2000
    for _ in range(M):
        W=np.c_[rng.uniform(.19,.32,4),np.r_[rng.uniform(.016,.05,3),rng.uniform(.05,.109)]]
        conv+=tryit(W,'random0001')
    print('random 0001-cell seeds',M,'converged',conv,'time',time.time()-t0)
    for k,L in sorted(allq.items()):
        for o in L:
            mind=max(np.max(abs(o[0]-np.roll(o[0],-p,0))) for p in (2,))
            print(k,'hits',o[1],o[2],'period4' if mind>1e-6 else 'period<4',np.array2string(o[0].ravel(),precision=10))
    T=[o[0] for o in allq.get(('0001',True),[])]
    json.dump([o.tolist() for o in T],open('orbits_A.json','w'))
    for W in T:
        print('RESIDUAL A',np.max(abs(F(W,G,S,N,H))),' difference from order 30, step 0.06',np.max(abs(newton(W,G,S,30,.06,10)[0]-W)))
        for i,p in enumerate(W):
            a=step(p[0],p[1],G,S,N,H,z);n=a[3]
            th=S*p[0];b=S*a[0]
            rf=(np.cos(2*b)**2*(p[1]*th*th+1-np.cos(b+G))+np.cos(b-G)-1)/b**2
            print(i,'x,r=%.16f %.16f T=%.14f'%(p[0],p[1],a[2]),'zeros(t,h\',theta)=',[tuple(float(q) for q in z[j]) for j in range(n)],'formula minus reset, r %.1e'%(rf-a[1]))
    print('total time',time.time()-t0)
if __name__=='__main__': main()
