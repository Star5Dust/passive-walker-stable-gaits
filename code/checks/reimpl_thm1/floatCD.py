"""Floating-point search for counterexamples to C and D. Encode periodic orbits by the side of the critical line in r. Use spline seeds and Newton multiple shooting with the full map.
python -B floatCD.py NMAX CAP SLOPE ..."""
from fl import *
import sys,time
from scipy.interpolate import RectBivariateSpline as RBS
def necklaces(n):
    v=np.arange(2**n,dtype=np.int64);m=v.copy();w=v.copy();prim=np.ones(len(v),bool)
    for k in range(1,n):
        w=((w<<1)&(2**n-1))|(w>>(n-1));m=np.minimum(m,w)
        if n%k==0: prim&=w!=v
    v=v[(m==v)&prim];return ((v[:,None]>>np.arange(n))&1).astype(int)
@njit(cache=True)
def shoot(X,z,it):
    """Cyclic multiple shooting with Newton iteration. Return resid and det arrays."""
    n=X.shape[0];J=np.empty((n,8));last=1e9
    for q in range(it):
        for i in range(n):
            if not (.15<X[i,0]<.36 and .004<X[i,1]<.14): return 1e9,J
            if Pf(X[i,0],X[i,1],z,J[i]): return 1e9,J
        res=0.
        # d_{i+1}=A_i d_i + c_i ; d_n=d_0 
        M=np.eye(2);c=np.zeros(2)
        # Use a dense cyclic matrix for stability.
        G=np.zeros((2*n,2*n));b=np.zeros(2*n)
        for i in range(n):
            k=(i+1)%n
            for a in range(2):
                e=J[i,a]-X[k,a];b[2*i+a]=e;res=max(res,abs(e))
                G[2*i+a,2*k+a]+=1.
            G[2*i,2*i]-=J[i,2];G[2*i,2*i+1]-=J[i,3];G[2*i+1,2*i]-=J[i,5];G[2*i+1,2*i+1]-=J[i,6]
        if res<3e-11: return res,J
        if q>4 and res>last: return 1e9,J
        last=res
        d=np.linalg.solve(G,b)
        s=min(1.,.02/(np.max(np.abs(d))+1e-300))
        for i in range(n): X[i,0]+=s*d[2*i];X[i,1]+=s*d[2*i+1]
    return 1e9,J
def cycles(g,n,cap=10**9,rng=np.random.default_rng(1)):
    z=zof(g);xs=np.linspace(.17,.335,70);rs=np.linspace(.008,.114,90);o=mapgrid(xs,rs,z);ok=np.isfinite(o[...,0]).all()
    if not ok: raise RuntimeError('nan in spline grid')
    sx=RBS(xs,rs,o[...,0]);sr=RBS(xs,rs,o[...,1])
    out=[]
    S=necklaces(n)
    if len(S)>cap: S=S[rng.choice(len(S),cap,replace=False)]
    m=len(S);X=np.full((m,n),.25);Rr=np.where(S==1,.075,.035)
    # Critical line: dr'/dr=0
    rc=np.array([rs[np.argmin(sr(x,rs)[0])] for x in xs])
    for it in range(60):
        C=np.interp(X,xs,rc);tgt=np.roll(Rr,-1,1)
        lo=np.where(S==1,C,.009);hi=np.where(S==1,.1135,C);sg=np.where(S==1,1,-1)
        for b in range(22 if it>40 else 12):
            md=.5*(lo+hi);f=(sr.ev(X,md)-tgt)*sg;hi=np.where(f>0,md,hi);lo=np.where(f>0,lo,md)
        Rr=.5*(lo+hi);X=np.roll(sx.ev(X,Rr),1,1)
    X=np.clip(X,.175,.33);Rr=np.clip(Rr,.0095,.113)
    for i in range(m):
        P=np.stack([X[i],Rr[i]],1);res,J=shoot(P,z,14)
        if res<1e-9: out.append((P,J.copy()))
    return z,m,out
def main(a):
    g,nmax,cap=a;t0=time.process_time();z=zof(g);st=dict(inR=0,W=0);seen=set()
    mb=9.;mbp=None;u05=-9.;u05p=None;tm=9.;tmp=None;dW=0.;dWp=None;rW=0;cnt={};near=9.;gapL=-9;near05=9
    bad=[];gap=9.
    for n in range(1,nmax+1):
        _,m,o=cycles(g,n,cap);k=0
        for P,J in o:
            # Least period and duplicate removal
            if any(n%d==0 and np.abs(P-np.roll(P,-d,0)).max()<1e-7 for d in range(1,n)): continue
            key=(n,)+tuple(np.round(sorted(P[:,0])[0:2],8) if n>1 else np.round(P[0],8))
            if key in seen: continue
            seen.add(key)
            if not ((P[:,0]>=.19)&(P[:,0]<=.32)&(P[:,1]>=.016)&(P[:,1]<=.109)).all(): 
                d=max((.19-P[:,0]).max(),(P[:,0]-.32).max(),(.016-P[:,1]).max(),(P[:,1]-.109).max());gap=min(gap,d);continue
            k+=1
            b=min((P[:,0]-.19).min(),(.32-P[:,0]).min(),(P[:,1]-.016).min(),(.109-P[:,1]).min())
            if b<mb: mb=b;mbp=(n,P[np.argmin(np.minimum(P[:,1]-.016,.109-P[:,1]))].tolist())
            Q=np.roll(P,-1,0);tu=np.array([tuf(q[0],q[1],z) for q in Q]);det=np.abs(J[:,2]*J[:,6]-J[:,3]*J[:,5])
            for i in range(n):
                if abs(P[i,1]-.05)<.003 and tu[i,1]>u05: u05=tu[i,1];u05p=(n,P[i].tolist())
                near05=min(near05,abs(P[i,1]-.05))
                if P[i,1]>=.05 and abs(tu[i,1])<=ee:
                    d=min(tu[i,0]-ILO,IHI-tu[i,0]);
                    if d<tm: tm=d;tmp=(n,P[i].tolist(),tu[i].tolist())
                if P[i,1]>=.05: near=min(near,abs(tu[i,1]))
            if ((P[:,1]<.05)|(tu[:,1]<ee)).all():
                rW+=1;i=int(np.argmax(det))
                if det[i]>dW: dW=float(det[i]);dWp=(n,P[i].tolist(),tu[i].tolist())
        cnt[n]=k
    return f"γ={g} orbit counts (in R) {cnt} W-type {rW}\n   C ∂R margin {mb:.5f} {mbp} minimum excursion of periodic orbits outside R {gap:.5f}\n   |r-.05|<.003 max u(Py)={u05:.6f} {u05p} nearest |r-.05|={near05:.2e}\n   r>=.05 and |u(Py)|<=e t margin {tm:.6f} {tmp} ; r>=.05 min|u(Py)|={near:.2e}\n   D max|det| (W-type) {dW:.5f} {dWp}  CPU {time.process_time()-t0:.0f}s"
if __name__=="__main__":
    from multiprocessing import Pool
    nmax=int(sys.argv[1]);cap=int(sys.argv[2]);gs=[float(x) for x in sys.argv[3:]]
    with Pool(5) as p:
        for r in p.imap_unordered(main,[(g,nmax,cap) for g in gs]): print(r,flush=True)
