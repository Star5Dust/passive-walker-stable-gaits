"""Verify C and D on all z slabs and the graph part of E.
The outer graph traps periodic orbits in cyclic SCCs. Arguments are slab count, maximum level and workers."""
from cellmap import *
import sys,time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
VERB=False
X0,X1,RR0,RR1=.19,.32,.016,.109
@njit(cache=True)
def edges(C,o,idx,nx,nr,hx,hr,wx,wr):
    """idx maps cells to indices or -1. Add edges for possible intersections with closed target cells."""
    src=[];dst=[]
    for i in range(len(C)):
        if not np.isfinite(o[i,:18]).all():
            for k in range(len(C)): src.append(i);dst.append(k)
            continue
        c0,c1,a,b,c,d,e0,e1=o[i,:8]
        i0=max(0,int(np.floor((o[i,14]-X0)/hx-1e-6)));i1=min(nx-1,int(np.floor((o[i,15]-X0)/hx+1e-6)))
        j0=max(0,int(np.floor((o[i,16]-RR0)/hr-1e-6)));j1=min(nr-1,int(np.floor((o[i,17]-RR0)/hr+1e-6)))
        n1=(-c,a);n2=(-d,b);W1=abs(n1[0]*b+n1[1]*d)*wr;W2=abs(n2[0]*a+n2[1]*c)*wx
        for p in range(i0,i1+1):
            for q in range(j0,j1+1):
                k=idx[p,q]
                if k<0: continue
                dx=C[k,0]-c0;dr=C[k,1]-c1
                if abs(n1[0]*dx+n1[1]*dr)>W1+abs(n1[0])*(e0+wx)+abs(n1[1])*(e1+wr)+1e-12: continue
                if abs(n2[0]*dx+n2[1]*dr)>W2+abs(n2[0])*(e0+wx)+abs(n2[1])*(e1+wr)+1e-12: continue
                src.append(i);dst.append(k)
    return np.array(src),np.array(dst)
def scc(n,s,d,keep=None):
    if keep is not None: m=keep[s]&keep[d];s,d=s[m],d[m]
    if len(s)==0: return np.zeros(n,bool),np.zeros(n,int)
    nc,l=connected_components(csr_matrix((np.ones(len(s),np.int8),(s,d)),shape=(n,n)),connection='strong')
    size=np.bincount(l,minlength=nc);ok=size[l]>1;ok[s[s==d]]=True
    if keep is not None: ok&=keep
    return ok,l
def level(I,L,z,wz,D):
    """I contains integer indices of shape (m,2) at level L."""
    n=2**L;hx=(X1-X0)/n;hr=(RR1-RR0)/n;wx=hx/2*(1+1e-9);wr=hr/2*(1+1e-9)
    C=np.stack([X0+(I[:,0]+.5)*hx,RR0+(I[:,1]+.5)*hr],1)
    o=cells(C,wx,wr,z,wz,D,(T2,T3)[D-2],(M2,M3)[D-2])
    idx=np.full((n,n),-1,np.int64);idx[I[:,0],I[:,1]]=np.arange(len(I))
    s,d=edges(C,o,idx,n,n,hx,hr,wx,wr);return C,o,s,d,wx,wr
def checks(I,L,C,o,s,d,wx,wr):
    """Return rigorous C1..C3 and D margins and SCCs. Negative margins are unresolved."""
    n=2**L;ok,l=scc(len(I),s,d);P=C[ok];q=o[ok]
    if not np.isfinite(q[:,:18]).all(): return ok,None
    c1=min((P[:,0]-wx-X0).min(),(X1-P[:,0]-wx).min(),(P[:,1]-wr-RR0).min(),(RR1-P[:,1]-wr).min())
    m=abs(P[:,1]-.05)<=wr+1e-12;c2=(-ee-q[m,13]).min() if m.any() else 9.
    m=(P[:,1]+wr>=.05-1e-12)&(q[:,12]<=ee+1e-12)&(q[:,13]>=-ee-1e-12)
    c3=min((q[m,10]-ILO).min(),(IHI-q[m,11]).min()) if m.any() else 9.
    kw=ok&((C[:,1]-wr<.05+1e-12)|(o[:,12]<ee+1e-12));w,_=scc(len(I),s,d,kw)
    c4=(.685-np.maximum(abs(o[w,8]),abs(o[w,9]))).min() if w.any() else 9.
    return ok,(c1,c2,c3,c4,int(w.sum()))
def sub(J): return np.concatenate([2*J+np.array(q) for q in ((0,0),(0,1),(1,0),(1,1))])
def dphase(I,L,z,wz,Lmax,dep,hist):
    """Refine the W subgraph (r<.05 or u(Py)<e throughout), then bisect z if needed. Return minimum margin, unresolved count and first bad cell."""
    top=L+3
    while len(I):
        C,o,s,d,wx,wr=level(I,L,z,wz,2);fl=np.isnan(o[:,0])
        kw=fl|((C[:,1]-wr<.05+1e-12)|(o[:,12]<ee+1e-12));w,_=scc(len(I),s,d,kw)
        m=-9. if (fl&w).any() else ((.685-np.maximum(abs(o[w,8]),abs(o[w,9]))).min() if w.any() else 9.)
        hist.append((dep,L,len(I),int(w.sum()),round(float(m),3)))
        if VERB: print('  D',hist[-1],len(s),flush=True)
        if m>0: return m,0,None
        if L>=min(top,Lmax) or w.sum()>6000: break
        I=sub(I[w]);L+=1
    if len(I)==0: return 9.,0,None
    if dep>=5: return m,1,(z,wz,C[w][np.nanargmax(np.abs(o[w,9]))].tolist())
    r=[dphase(sub(I[w]),L+1,z+q*wz/2,wz/2*(1+1e-9),Lmax,dep+1,hist) for q in (-1,1)]
    return min(x[0] for x in r),sum(x[1] for x in r),r[0][2] or r[1][2]
def slab(a):
    """Pass all SCC cells to phase D once phase C succeeds."""
    z,wz,Lmax=a;t0=time.process_time();n=32
    I=np.array([(i,j) for i in range(n) for j in range(n)]);L=5;hist=[]
    while True:
        C,o,s,d,wx,wr=level(I,L,z,wz,2 if L>6 else 3)
        ok,m=checks(I,L,C,o,s,d,wx,wr);hist.append((L,len(I),int(ok.sum())))
        if VERB: print(hist[-1],m,np.isnan(o[:,0]).sum(),len(s),round(time.process_time()-t0),flush=True)
        if m is not None and min(m[:3])>0 or L>=9: break
        I=sub(I[ok]);L+=1
    if m is None: return z,wz,(-9.,)*4,hist,0.
    if m[3]>0: return z,wz,m[:4],hist,time.process_time()-t0
    x=dphase(sub(I[ok]),L+1,z,wz,Lmax,0,hist)
    if x[2]: hist.append(('unresolved D slabs',x[1],x[2]))
    return z,wz,m[:3]+(x[0] if x[1]==0 else -abs(x[0]),),hist,time.process_time()-t0
if __name__=="__main__":
    from multiprocessing import Pool
    ns,Lmax,N=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]);z0,z1=zof(.0165)-1e-9,zof(.028)+1e-9;h=(z1-z0)/ns
    J=[(z0+(i+.5)*h,h/2*(1+1e-9),Lmax) for i in range(ns)]
    if len(sys.argv)>4: J=[J[int(q)] for q in sys.argv[4].split(',')]
    t=time.time();bad=0;mn=[9.]*4;cpu=0
    with Pool(N) as p:
        for z,wz,m,hist,c in p.imap(slab,J):
            g=lambda q:.018*(1.065+.095*q)**3
            good=m is not None and min(m[:4])>0;bad+=not good;cpu+=c
            if m: mn=[min(x,y) for x,y in zip(mn,m)]
            print(f"γ∈[{g(z-wz):.6f},{g(z+wz):.6f}]",'PASS' if good else 'unresolved',m and [round(float(x),6) for x in m],hist,round(c),flush=True)
    print('slabs',len(J),'unresolved slabs',bad,'minimum margins C(∂R),C(r=.05),C(t),D =',mn,'CPU',round(cpu),'wall',round(time.time()-t))
