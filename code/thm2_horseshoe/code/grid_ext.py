from tm import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
S0=float(os.environ['S0']);SW=float(os.environ['SW'])
lo=np.array([.19,.016]);wid=np.array([.13,.093])
def S(g):
 s=(g/.018)**(1/3)
 if g==.004:
  from fractions import Fraction
  q=Fraction(s);e=Fraction('1e-15')
  assert (q-e)**3<=Fraction(2,9)<=(q+e)**3
 return s
def build(key):
 i,j,k,nx,nr,ns=key
 c=lo+wid*(np.array([i,j])+.5)/[nx,nr];w=wid/[nx,nr]/2
 return run([*c,S0+(k+.5)*SW/ns if ns else S(.004)],[*w,(SW/2)/ns if ns else 0])
pairs=np.array([(i,j,idx[tuple(a-b)],math.prod(math.comb(int(x),int(y)) for x,y in zip(a,b))) for i,a in enumerate(ex) for j,b in enumerate(ex) if np.all(a>=b)])
@njit
def evaluate(p,c,w):
 u=np.ones(m);v=np.ones(m);z=np.zeros(m)
 for i in range(m):
  for j in range(dim):
   for k in range(ex[i,j]):
    u[i]*=c[j];v[i]*=w[j]
 for k in range(len(pairs)):
  i,j,l,f=pairs[k]
  z[j]+=p[i]*u[l]*f
 e=p[-1]+1.e-12
 for i in range(1,m):e+=abs(z[i])*v[i]
 return z[0]-e,z[0]+e
@njit
def bounds(I,n,keys,which,polys,sl,su):
 a=np.empty_like(I);b=np.empty_like(I)
 for h in range(len(I)):
  q=which[h];i,j,k,nx,nr,ns=keys[q]
  c=np.array([(2*I[h,0]+1)*nx/n-2*i-1,(2*I[h,1]+1)*nr/n-2*j-1,(sl+su)*ns-2*k-1])
  w=np.array([nx/n,nr/n,(su-sl)*ns])
  for l in range(2):
   L,U=evaluate(polys[q,l],c,w)
   x=(L-lo[l])*n/wid[l];y=(U-lo[l])*n/wid[l]
   if not (-2.**63<=x<=y<2.**63):raise ArithmeticError('invalid grid bounds')
   a[h,l]=max(0,min(n,math.floor(x)))
   b[h,l]=max(0,min(n,math.ceil(y)))
 return a,b
def scc(n,I,L,U):
 count=(U-L).prod(1);s=np.repeat(np.arange(len(I)),count)
 k=np.arange(len(s))-np.repeat(count.cumsum()-count,count);w=(U-L)[s,1]
 dest=(L[s,0]+k//w)*n+L[s,1]+k%w;ids=I[:,0]*n+I[:,1]
 t=np.searchsorted(ids,dest).clip(0,len(ids)-1);ok=ids[t]==dest
 A=csr_matrix((np.ones(ok.sum()),(s[ok],t[ok])),shape=(len(I),)*2)
 _,c=connected_components(A,connection='strong')
 return I[(np.bincount(c)[c]>1)|(A.diagonal()>0)]
def check_gradient(p,label):
 # Only X and L go to evaluate. Round each product and addition upwards.
 if np.any(p[:,:,m:]<0):raise ArithmeticError('negative mass or remainder')
 if not np.isfinite(p).all():raise ArithmeticError('nonfinite model')
 g=np.zeros(p.shape[:2])
 for i in range(1,m):
  term=np.nextafter(abs(p[:,:,i])*deg[i],np.inf)
  g=np.nextafter(g+term,np.inf)
 peak=g.max()
 print(label,len(p),'G upper',format(peak,'.17g'),file=sys.stderr,flush=True)
 if not peak<.056:raise ArithmeticError('gradient mass')
def pack(cache):
 keys=np.array(list(cache));p=np.array([v[:3] for v in cache.values()]);stats=np.array([v[3:] for v in cache.values()])
 assert np.all(p[:,0,m:]>=0)
 assert np.isfinite(p).all() and np.max(np.sum(abs(p[:,:,:m]),axis=2))<1 and np.min(p[:,0,0]-p[:,0,m+1:].sum(1))>.01
 if not np.isfinite(stats).all():raise ArithmeticError('nonfinite stats')
 check_gradient(p[:,1:],__file__+' pack')
 return keys,p,stats
def c4():
 t=time.perf_counter();cache={};bad=set()
 I=np.indices((64,64)).reshape(2,-1).T
 for l in range(6,29):
  n=2**l;use={}
  for a,b in I:
   nx,nr=8,32
   while True:
    key=(a*nx//n,b*nr//n,0,nx,nr,0)
    if key not in bad and key not in cache:
     try:cache[key]=build(key)
     except ValueError:bad.add(key)
    if key in cache:
     _,X,L,*_=cache[key]
     if max(X[-1]/.13,L[-1]/.093)*n<.18:break
    nx*=2;nr*=2
    assert nr<=n,(key,cache.get(key))
   use[key]=cache[key]
  keys,p,stats=pack(use)
  look={key:i for i,key in enumerate(use)}
  def find(a,b):
   nx,nr=8,32
   while (a*nx//n,b*nr//n,0,nx,nr,0) not in look:nx*=2;nr*=2
   return look[a*nx//n,b*nr//n,0,nx,nr,0]
  L,U=bounds(I,n,keys,np.array([find(a,b) for a,b in I]),p[:,1:],0.,0.)
  J=scc(n,I,L,U)
  print(n,len(I),len(J),len(cache),len(bad),p[:,:,-1].max(0),stats[:,:2].min(0),time.perf_counter()-t,flush=True)
  if l>=26:
   Z=lo+(J+.5)*wid/n
   for c in [[.2532405919804675,.044313422035952295],[.24562770499078762,.09702651585030055]]:
    B=Z[(Z[:,1]>.07)==(c[1]>.07)]
    print(c,len(B),np.max(abs(B-c),axis=0)+wid/n/2)
   if np.all(np.min([np.max(abs(Z-c)+wid/n/2,axis=1) for c in [[.2532405919804675,.044313422035952295],[.24562770499078762,.09702651585030055]]],axis=0)<1.989e-8):break
  I=(J[:,None,:]*2+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
  I=I[np.lexsort((I[:,1],I[:,0]))]
 keys,p,stats=pack(cache)
 np.savez('logs/c4.npz',keys=keys,p=p,stats=stats,J=J,n=n)
if __name__=='__main__' and sys.argv[3]=='c4':c4()
def probe():
 run([.25,.04,.8],[.001,.001,.001])
 for i,j,k in [(3,27,0),(0,31,0),(7,0,7),(0,0,0),(7,31,7),(3,9,4),(0,31,7),(7,0,0)]:
  c=lo+wid*(np.array([i,j])+.5)/[8,32]
  for factor in [2,1.5,1,.75,.5,.25]:
   t=time.perf_counter()
   try:
    b,X,L,*info=run([*c,S0+(k+.5)*SW/8],factor*np.array([.13/16,.093/64,(SW/2)/8]))
    print(i,j,k,factor,b[-1],X[-1],L[-1],*info,time.perf_counter()-t)
   except ValueError as e:print(i,j,k,factor,e,time.perf_counter()-t)
if __name__=='__main__' and sys.argv[3]=='probe':probe()
def cover():
 t=time.perf_counter();cpu=time.process_time()
 cache={};bad={}
 def visit(key,depth):
  i,j,k,nx,nr,ns=key
  try:
   p=build(key)
   if p[1][-1]<5.e-5 and p[2][-1]<6.e-5:
    cache[key]=p;return
   reason='wide'
  except ValueError as e:reason=str(e)
  bad[reason]=bad.get(reason,0)+1
  axis=[0,2,1,0,2,1][depth]
  for l in range(2):
   child=list(key);child[axis]=2*child[axis]+l;child[axis+3]*=2
   visit(tuple(child),depth+1)
 for k in range(8):
  for i in range(8):
   for j in range(32):visit((i,j,k,8,32,8),0)
  print(k,len(cache),bad,time.perf_counter()-t,time.process_time()-cpu,flush=True)
 keys,p,stats=pack(cache)
 print('sizes',np.unique(keys[:,3:],axis=0,return_counts=True),'error',p[:,:,-1].max(0),'min',stats.min(0),'max',stats.max(0),'bmin',np.min(p[:,0,0]-p[:,0,m+1:].sum(1)))
 np.savez('logs/ext_c2.npz',keys=keys,p=p,stats=stats)
if __name__=='__main__' and sys.argv[3]=='cover':cover()

@njit
def core(n,L,U):
 K=np.ones(n*n,np.bool_)
 for it in range(n*n+1):
  S=np.zeros((n+1,n+1),np.int64);F=np.zeros_like(S)
  for i in range(n):
   for j in range(n):S[i+1,j+1]=S[i,j+1]+S[i+1,j]-S[i,j]+K[i*n+j]
  count=0
  for h in range(n*n):
   if not K[h]:continue
   a,b=L[h];c,e=U[h]
   if S[c,e]+S[a,b]>S[a,e]+S[c,b]:
    F[a,b]+=1;F[c,e]+=1;F[a,e]-=1;F[c,b]-=1
   else:K[h]=False;count+=1
  for i in range(n):
   for j in range(n):
    if i:F[i,j]+=F[i-1,j]
    if j:F[i,j]+=F[i,j-1]
    if i*j:F[i,j]-=F[i-1,j-1]
    if K[i*n+j] and F[i,j]==0:K[i*n+j]=False;count+=1
  if count==0:return K,it
 raise ValueError
def c2(n,ns):
 t=time.perf_counter();cpu=time.process_time()
 data=np.load('logs/ext_c2.npz');keys=data['keys'];p=data['p']
 check_gradient(p[:,1:],__file__+' c2')
 I=np.indices((n,n)).reshape(2,-1).T
 margins=[];bags=[]
 for l in sorted(range(ns),key=lambda l:abs(l/ns-.22)):
  Q=np.full((n,n),-1,dtype=np.int64)
  for h,(i,j,k,nx,nr,nz) in enumerate(keys):
   assert ns%nz==n%nx==n%nr==0
   if l*nz//ns!=k:continue
   z=Q[i*n//nx:(i+1)*n//nx,j*n//nr:(j+1)*n//nr]
   assert (z==-1).all()
   z[:]=h
  assert Q.min()>=0
  L,U=bounds(I,n,keys,Q.ravel(),p[:,1:],l/ns,(l+1)/ns)
  K,it=core(n,L,U);J=I[K]
  M=np.r_[J.min(0),n-1-J.max(0)]
  print(l,.018*(S0+SW*l/ns)**3,.018*(S0+SW*(l+1)/ns)**3,len(J),*M,it,flush=True)
  margins.append(M);bags.append(np.packbits(K))
 print('min',np.min(margins,axis=0),'wall',time.perf_counter()-t,'cpu',time.process_time()-cpu)
 np.savez('logs/ext_core.npz',n=n,ns=ns,order=sorted(range(ns),key=lambda l:abs(l/ns-.22)),bits=bags)
if __name__=='__main__' and sys.argv[3]=='c2':c2(int(sys.argv[4]),int(sys.argv[5]))
