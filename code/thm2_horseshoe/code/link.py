# Enclose the maximal invariant set in the union of both h-sets.
# Run with S0=1.1 SW=0.0625 python -B code/link.py 4 3 link
import json
from fractions import Fraction
from grid_ext import *
from mpmath import iv,mpf
iv.dps=30
d=np.load('logs/ext_c2.npz');keys=d['keys'];p=d['p']
ga,gb=.0279949,.0280051  # Extra width covers decimal endpoints.
assert S0==1.1 and SW==.0625
sl=(S(ga)-S0)/SW-1e-10;su=(S(gb)-S0)/SW+1e-10
assert np.isfinite([sl,su]).all()
assert 0<=sl<su<=1
def gamma_exact(u):
 return Fraction('0.018')*(Fraction('1.1')+Fraction('0.0625')*Fraction(u))**3
assert gamma_exact(sl)<=Fraction('0.0279949')
assert gamma_exact(su)>=Fraction('0.0280051')
print('exact endpoint coverage PASS',sl,su,file=sys.stderr,flush=True)
sel=np.array([k*1.<=sl*ns and su*ns<=k+1. for i,j,k,nx,nr,ns in keys])
keys=keys[sel];p=p[sel];print('gamma slab',ga,gb,'normalized s',sl,su,'models',len(keys),flush=True)
models=p[:,1:]
check_gradient(models,'link')
coeff=np.zeros(models.shape[:2])
for i in range(m):
 coeff=np.nextafter(coeff+abs(models[:,:,i]),np.inf)
# evaluate uses the last column alone as E(p), before its 1e-12 allowance.
remainder=np.nextafter(models[:,:,-1],np.inf)
print('link coefficient sum upper',format(coeff.max(),'.17g'),'E upper',format(remainder.max(),'.17g'),file=sys.stderr,flush=True)
assert coeff.max()<1, 'link coefficient sum'
assert remainder.max()<1e-4, 'link remainder E'
@njit
def core_mask(n,K,L,U):
 it=0
 while True:
  it+=1
  Z=np.zeros((n+1,n+1),np.int64);F=np.zeros_like(Z);count=0
  for i in range(n):
   for j in range(n):Z[i+1,j+1]=Z[i,j+1]+Z[i+1,j]-Z[i,j]+K[i,j]
  for i in range(n):
   for j in range(n):
    if not K[i,j]:continue
    a,b=L[i,j];c,e=U[i,j]
    if c>a and e>b and Z[c,e]+Z[a,b]>Z[a,e]+Z[c,b]:
     F[a,b]+=1;F[c,e]+=1;F[a,e]-=1;F[c,b]-=1
    else:K[i,j]=False;count+=1
  for i in range(n):
   for j in range(n):
    if i:F[i,j]+=F[i-1,j]
    if j:F[i,j]+=F[i,j-1]
    if i*j:F[i,j]-=F[i-1,j-1]
    if K[i,j] and F[i,j]==0:K[i,j]=False;count+=1
  if count==0:return K,it
H=json.load(open('code/hsets_g028.json'))
cosm=iv.cos
G=iv.mpf([ga,gb]);sI=(G/iv.mpf('0.018'))**(iv.mpf(1)/3)
def inside(i,j,n):
 x=iv.mpf([lo[0]+wid[0]*i/n-1e-13,lo[0]+wid[0]*(i+1)/n+1e-13]);r=iv.mpf([lo[1]+wid[1]*j/n-1e-13,lo[1]+wid[1]*(j+1)/n+1e-13])
 th=x*sI;om=-iv.sqrt(2*(r*th**2+2*iv.sin((th-G)/2)**2))
 best=-9
 for q in '01':
  h=H[q];A=[[iv.mpf(v) for v in w] for w in h['A']]
  a=th-h['zr'][0];b=th+om-h['zr'][1];D=A[0][0]*A[1][1]-A[0][1]*A[1][0]
  al=(A[1][1]*a-A[0][1]*b)/D;be=(A[0][0]*b-A[1][0]*a)/D
  ratios=[abs(2*(v-(e[0]+iv.mpf(e[1]))/2)/(iv.mpf(e[1])-e[0])) for v,e in((al,h['al']),(be,h['be']))]
  assert all(math.isfinite(float(z)) for r0 in ratios for z in (r0.a,r0.b))
  m=1-max(r0.b for r0 in ratios)
  assert math.isfinite(float(m.a))
  best=max(best,float(m.a))
 return best
K=np.ones((192,192),np.bool_);n=192
while n<=12288:
 t=time.perf_counter()
 # Find the unique model covering each cell.
 I=np.argwhere(K);Q=np.full(len(I),-1)
 for h,(i,j,k,nx,nr,ns) in enumerate(keys):
  assert n%nx==0 or n<nx
  hit=(I[:,0]*nx//n==i)&(I[:,1]*nr//n==j);assert (Q[hit]==-1).all();Q[hit]=h
 assert (Q>=0).all() and n%keys[:,3].max()==0 and n%keys[:,4].max()==0,(keys[:,3:5].max(0),)
 l,u=bounds(I,n,keys,Q,p[:,1:],sl,su)
 L=np.zeros((n,n,2),np.int64);U=L.copy();L[K]=l;U[K]=u
 K,it=core_mask(n,K,L,U);J=np.argwhere(K)
 M=np.array([inside(i,j,n) for i,j in J]) if len(J)<60000 else np.array([-9])
 assert np.isfinite(M).all()
 print(n,len(I),len(J),it,'worst margin',M.min(),'outside',(M<=0).sum(),'box',J.min(0),n-1-J.max(0),round(time.perf_counter()-t,1),flush=True)
 if M.min()>0:print('LINK PROVED');np.savez('logs/link.npz',n=n,J=J,M=M);break
 K=np.repeat(np.repeat(K,2,0),2,1);n*=2
