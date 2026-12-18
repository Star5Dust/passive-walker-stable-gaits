"""Adaptive verification. Arguments are parts A1,A2,B and worker count."""
from maps import *
import sys,time
from multiprocessing import Pool
tol=1e-12
def iv(q): return q[0]-q[1],q[0]+q[1]
def check(part,c,w):
    """Return success and rigorous lower margins"""
    o,code=Pbox(c,w,True,3)
    if code or not np.isfinite(o[:,:,:4]).all(): return -1.
    Tl,Th=iv(o[0,:,0]);Ul,Uh=iv(o[1,:,0]);aT=max(abs(Tl),abs(Th))
    if part=='A1':
        tmin=max(0.,abs(c[0])-w[0])-tol
        return min(Tl-ILO,IHI-Th,max(dd-aT,tmin-aT))-tol,
    if part=='A2': return ((-ee-Uh) if c[1]>0 else (Ul-ee))-tol,
    a=[iv(o[0,:,1]),iv(o[0,:,2]),iv(o[1,:,1]),iv(o[1,:,2])]
    ab=[max(abs(x),abs(y)) for x,y in a]
    def mul(p,q):
        l=[x*y for x in p for y in q];return min(l),max(l)
    p=mul(a[0],a[3]);q=mul(a[1],a[2]);dl,dh=p[0]-q[1]-tol,p[1]-q[0]+tol
    r=fromstrip(var(0,c[0],w[0],4),var(1,c[1],w[1],4),var(2,c[2],w[2],4),1,T1)[1]
    return (dd-aT-tol,1-ab[0]-ab[1]/5-tol,-a[3][1]-5*ab[2]-1-tol,dl,1-dh,.05-iv(r[:,0])[1]-tol)
SC=np.array([.01,.0003,.5])
def work(a):
    part,c,w=a;st=[(np.array(c),np.array(w),0)];n=0;mn=None;bad=[]
    t0=time.process_time()
    while st:
        c,w,dep=st.pop();n+=1;m=check(part,c,w)
        if isinstance(m,tuple) and min(m)>0:
            mn=m if mn is None else tuple(map(min,mn,m));continue
        if dep>24: bad.append((c.tolist(),w.tolist(),m));continue
        i=int(np.argmax(w/SC));w2=w.copy();w2[i]*=.5
        for s in (-1,1):
            c2=c.copy();c2[i]+=s*w2[i];w3=w2.copy();w3[i]*=1+1e-9;st.append((c2,w3,dep+1))
    return n,mn,bad,time.process_time()-t0
def grid(part):
    z0,z1=zof(.0165)-1e-9,zof(.028)+1e-9
    tl,th=(-dd,dd) if part=='B' else (ILO,IHI)
    nt,nz=(4,10) if part=='B' else (14,10)
    J=[]
    for i in range(nt):
        for k in range(nz):
            t=(th-tl)/nt;z=(z1-z0)/nz
            for u in ((-ee,ee) if part=='A2' else (0.,)):
                J.append((part,[tl+(i+.5)*t,u,z0+(k+.5)*z],[t/2*(1+1e-9),1e-18 if part=='A2' else ee*(1+1e-9),z/2*(1+1e-9)]))
    return J
if __name__=="__main__":
    N=int(sys.argv[2]) if len(sys.argv)>2 else 5
    for part in sys.argv[1].split(','):
        J=grid(part);t=time.time()
        with Pool(N) as p: R=p.map(work,J,chunksize=1)
        ms=[r[1] for r in R if r[1] is not None]
        print(part,'blocks',len(J),'boxes',sum(r[0] for r in R),'unresolved',sum(len(r[2]) for r in R),'lower margins',np.min(ms,0).tolist(),'CPU s',round(sum(r[3] for r in R),1),'wall',round(time.time()-t,1),flush=True)
        for r in R:
            for b in r[2][:2]: print('  BAD',b)
