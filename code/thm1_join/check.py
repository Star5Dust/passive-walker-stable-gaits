import os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
os.environ.setdefault('NUMBA_CACHE_DIR',str(root/'cache'))
sys.dont_write_bytecode=True
sys.path.insert(0,str(root/'../thm1_stable_gaits/code'))
start=time.perf_counter(),time.process_time()
from grid import *
from flint import ctx,arb_mat
ctx.prec=96
def need(ok,*why):
 if not ok: raise ArithmeticError(*why)
def finite(values):
 need(all(x.is_finite() for x in values))
 return values
def modelbox(c,w):
 b,X,R,a,u,res,it=run(c,w)
 need(np.isfinite([b,X,R]).all() and np.isfinite(a+u+res) and low(b)>.01 and max(norm(X),norm(R))<1 and min(a,u)>0,c)
 return np.array([X,R])
s0=(arb(2)/9).root(3);s1=(arb(11)/12).root(3)
targets=np.array([[.25792274,.034996009],[.24362133,.050959986],[.25135629,.04125944]])
def endpoint(left=None):
 centers=np.vstack([targets,[.2428042,.10186652]]) if left is None else left
 partner=[1,0,2,3] if left is None else [0,1]
 signs=[1,1,-1,-1] if left is None else [1,-1]
 exact=s1 if left is None else s0
 s=float(exact.mid());need(abs(exact-s)<arb(1e-15))
 first=6 if left is None else 8
 if left is not None:
  k=2**first
  Q=np.full((k,k),-1,dtype=np.int64);out=[]
  def tile(a,b,nx,nr):
   d=wid[:2]/[nx,nr]
   c=np.r_[lo[:2]+(np.array([a,b])+.5)*d,s]
   w=np.r_[.68*d,1e-8]
   try:
    p=modelbox(c,w)
   except ValueError:
    need(nr<k,a,b,nx,nr)
    for i,j in np.ndindex(2,2):tile(2*a+i,2*b+j,2*nx,2*nr)
    return
   Q[a*k//nx:(a+1)*k//nx,b*k//nr:(b+1)*k//nr]=len(out)
   out.append((c,w,p))
  for a,b in np.ndindex(8,32):tile(a,b,8,32)
  C,W,P=map(np.array,zip(*out))
 I=np.indices((2**first,2**first)).reshape(2,-1).T
 for j in range(first,21):
  n=2**j
  # Use only the original tiling, regenerate all selected polynomials.
  if j==6 and left is None:
   os.chdir(root/'../thm1_stable_gaits');Q,C,W,P=load();os.chdir(root);Q=Q[:,:,0];k=Q.shape[0]
   for ix in np.unique(Q):P[ix]=modelbox(C[ix],W[ix])
  if j in [10,14,17]:
   k={10:128,14:512,17:1024}[j]
   Q=np.full((k,k),-1,dtype=np.int64);out=[]
   for a,b in np.unique(I*k//n,axis=0):
    c=np.r_[lo[:2]+(np.array([a,b])+.5)*wid[:2]/k,s];w=np.r_[.68*wid[:2]/k,.0001]
    Q[a,b]=len(out);out.append((c,w,modelbox(c,w)))
   C,W,P=map(np.array,zip(*out))
  need((Q[I[:,0]*k//n,I[:,1]*Q.shape[1]//n]>=0).all())
  L,U,H=batch(I,n,s,1e-15,Q,C,W,P)
  need(np.isfinite(H).all() and (U>=L).all())
  # Enumerate image edges, keeping cells with a reverse edge (including loops).
  count=(U-L).prod(1);src=np.repeat(np.arange(len(I)),count)
  t=np.arange(len(src))-np.repeat(count.cumsum()-count,count);w=(U-L)[src,1]
  dest=(L[src,0]+t//w)*n+L[src,1]+t%w;ids=I[:,0]*n+I[:,1]
  dst=np.searchsorted(ids,dest).clip(0,len(ids)-1);ok=ids[dst]==dest
  a,b=src[ok],dst[ok]
  h=((L[b]<=I[a])&(I[a]<U[b])).all(1)
  I=I[np.unique(a[h])]
  print('grid, survivors, models',n,len(I),len(np.unique(Q[Q>=0])),flush=True)
  if j==20:break
  I=(I[:,None,:]*2+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
  I=I[np.lexsort((I[:,1],I[:,0]))]
 Z=lo[:2]+(I+.5)*wid[:2]/n
 dist=np.max(abs(Z[:,None,:]-centers)+wid[:2]/(2*n),axis=2)
 need(np.isfinite(dist).all())
 need(len(I)==(368 if left is None else 29) and dist.min(1).max()<(3.25e-6 if left is None else 5.76e-7))
 print('distance',dist.min(1).max())
 D=[]
 for i,c in enumerate(centers):
  z=np.r_[c,s];w=np.array([.0002,.0002,.0002])
  H=boxeval(modelbox(z,w),z,np.array([7e-6,7e-6,1e-15]),z,w)
  need(np.isfinite(H).all())
  y=H[:,0];gap=np.max(abs(y[:,0]-centers[partner[i]])+y[:,1])
  need(np.isfinite(gap))
  need(gap<(4.1e-5 if left is None else 2.4e-5))
  D.append(arb_mat(2,2,[arb(a,b) for a,b in H[:,1:].reshape(-1,2)]))
  print('image',i,gap)
 need(min(max(abs(x-y)) for i,x in enumerate(centers) for y in centers[:i])>.006)
 for i,j in enumerate(partner):
  v=(eye-D[j]*D[i]).det()
  print('det',i,v);need(v.is_finite() and signs[i]*v>0)
eye=arb_mat([[1,0],[0,1]])
def vec(v):return arb_mat([[arb(x)] for x in v])
def val(P,c,w,z,der):
 need(all(math.isfinite(b) and b>0 for b in w),'width')
 need(all(math.isfinite(p[-1]) and p[-1]>=0 for p in P),'remainder')
 u=[(x-arb(a))/arb(b) for x,a,b in zip(z,c,w)]
 need(all(abs(x)<.6 for x in u),'domain',u)
 # Cauchy on the normalized polydisc of radius 0.4.
 def one(p,d):
  v=arb(0);factor=arb(1)
  for j,k in enumerate(d):factor*=math.factorial(k)/(arb(w[j])**k)
  for y,e in zip(p,ex):
   if all(a>=b for a,b in zip(e,d)):
    t=arb(y)
    for x,a,b in zip(u,e,d):
     t*=math.comb(a,b)
     for _ in range(a-b):t*=x
    v+=t
  return factor*(v+arb(0,(arb(p[-1])/arb('.4')**sum(d)).upper()))
 return arb_mat([[one(p,d) for d in der] for p in P])
dirs=[(1,0,0),(0,1,0),(0,0,1)]
def slab(l,h,q):
 s=float(((l+h)/2).mid());S=arb(s,max(abs(l-s).upper(),abs(h-s).upper()))
 w=np.array([.00024,.00024,.003])
 c=np.r_[q,s];P=modelbox(c,w)
 for _ in range(3):
  z=list(map(arb,q))+[arb(s)]
  J=val(P,c,w,z,dirs[:2])-eye
  q=np.array([float(x.mid()) for x in (vec(q)-inverse(J)*(val(P,c,w,z,[(0,0,0)])-vec(q))).entries()])
 r=arb('0.00005')
 X=[arb(a)+arb(0,r.upper()) for a in q]
 # Mean Jacobian between the fixed center and any candidate in U.
 def step(U,t):
  J=val(P,c,w,[x.union(arb(y)) for x,y in zip(U,q)]+[t],dirs[:2])-eye
  F=val(P,c,w,list(map(arb,q))+[t],[(0,0,0)])-vec(q)
  return [arb(a)-b for a,b in zip(q,(inverse(J)*F).entries())]
 K=step(X,S)
 margin=min(finite([(r-abs(x-a)).lower() for x,a in zip(K,q)]))
 need(margin>0,'Newton',l,h,K,q)
 D=val(P,c,w,K+[S],dirs[:2])
 tr=D[0,0]+D[1,1];de=D.det();f=1+tr+de
 finite([1-tr+de,1-de,f,de])
 need(1-tr+de>0 and 1-de>0,'Jury',S,D)
 if f>0:kind=0;gap=f
 elif f<0:kind=2;gap=-f;need(de>0)
 else:
  kind=1;need(de>0)
  V=inverse(eye-D)*val(P,c,w,K+[S],dirs[2:])
  v=arb_mat([[V[0,0]],[V[1,0]],[1]])
  a,b=[val(P,c,w,K+[S],[tuple(x+y for x,y in zip(i,j)) for j in dirs])*v for i in dirs[:2]]
  gap=-((1+D[1,1])*a[0,0]+(1+D[0,0])*b[1,0]-D[1,0]*b[0,0]-D[0,1]*a[1,0])
  need(gap>0,'derivative',gap,S)
 def end(t):
  U=K
  for _ in range(2):U=step(U,t)
  return U
 Rmin=min(finite([v for x,a,b in zip(X,['.19','.016'],['.32','.109']) for v in ((x-arb(a)).lower(),(arb(b)-x).lower())]))
 need(Rmin>0)
 return q,kind,end(l),end(h),[margin,Rmin,1-tr+de,1-de,gap,de],X,S
def fixed():
 N=320
 edges=[s0+(s1-s0)*i/N for i in range(N+1)]
 q=np.array([.2532405919804675,.044313422035952295])
 times=[0.]*3;prev=None;stats=[[],[],[]];links=[];last=0
 g=arb('0.0150884379411194635622233646431', '3.2e-32')
 t=arb('0.237165863591579096079227815308','2.2e-31')
 v=arb('-0.231927076424014308581040732538','3.1e-31')
 sc=(g/arb('.018')).root(3);critical=[t/sc,(v*v/2+(t-g).cos()-1)/(t*t)]
 hit=0
 for i in range(N):
  tic=time.perf_counter()
  l,h=edges[i:i+2]
  need(h>l)
  q,k,L,H,M,X,S=slab(l,h,q)
  finite(L+H+M+X+[S])
  need(S.contains(l) and S.contains(h))
  need(k>=last);last=k;stats[k].append([float(y.lower()) for y in M])
  if prev:
   for a,b in [(L,prev[0]),(prev[1],X)]:
    for x,y in zip(a,b):
     gap=y.rad()-abs(x-y.mid());need(gap.is_finite() and gap>0);links.append(float(gap.lower()))
  else:
   gap=max(abs(x-y).upper() for x,y in zip(L,q0))
   print('start',L,gap);need(gap<arb('1e-7'))
  prev=X,H
  if l<sc and sc<h:
   offset=min((y.rad()-abs(x-y.mid())).lower() for x,y in zip(critical,X))
   need(k==1 and offset>0);print('critical margin',offset)
   print('critical',i,critical,S);hit+=1
  times[k]+=time.perf_counter()-tic
  if k==1:print('transition',i,l,h,M)
 need(np.isfinite(links).all() and all(np.isfinite(group).all() for group in stats))
 need(hit==1 and all(stats) and len(links)==4*(N-1))
 gap=max(abs(x-y).upper() for x,y in zip(H,targets[2]))
 print('finish',H,gap);need(gap<arb('7e-6'))
 print('count wall Newton R qplus 1-det signed_test det')
 for a,sec in zip(stats,times):print(len(a),sec,np.min(a,axis=0))
 print('links',min(links))
q0=np.array([.2532405919804675,.044313422035952295])

def inverse(J):
 d=J[0,0]*J[1,1]-J[1,0]*J[0,1]
 need(d.is_finite() and abs(d)>0,J,d)
 return arb_mat([[J[1,1],-J[0,1]],[-J[1,0],J[0,0]]])*(1/d)




if __name__=='__main__':
 with open('logs/check.txt','w',encoding='utf-8') as log:
  sys.stdout=log
  try:
   need(s0>0 and s1>s0 and (arb('.018')*s0**3-arb('.004')).contains(0) and (arb('.018')*s1**3-arb('.0165')).contains(0))
   need(arb('.003888')<arb('.004')<arb('.0150884379')<arb('.0150884381')<arb('.0165')<arb('.0176693748')<arb('.024617'))
   print('s endpoints',s0,s1)
   for fn in (fixed,endpoint):
    t=time.perf_counter();fn();print(fn.__name__,'wall',time.perf_counter()-t)
   print('PASS wall CPU',time.perf_counter()-start[0],time.process_time()-start[1])
  finally:sys.stdout=sys.__stdout__
 print('PASS logs/check.txt')


