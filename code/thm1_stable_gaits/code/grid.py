from build import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
pairs=np.array([(i,j,idx[tuple(a-b)],math.prod(math.comb(int(x),int(y)) for x,y in zip(a,b))) for i,a in enumerate(ex) for j,b in enumerate(ex) if np.all(a>=b)])
@njit(cache=True)
def boxeval(p,c,w,C,W):
 for j in range(3):
  if not (math.isfinite(W[j]) and W[j]>0 and w[j]>=0):raise ValueError('invalid width')
 for l in range(2):
  if not (math.isfinite(p[l,-1]) and p[l,-1]>=0):raise ValueError('invalid remainder')
 t=(c-C)/W;h=(w+1e-14)/W
 if not np.min(h)>0:raise ValueError('invalid normalized width')
 if not np.max(np.abs(t)+h)<.74:raise ValueError('domain')
 U=np.ones(m);V=np.ones(m)
 for i in range(m):
  for j in range(3):
   for k in range(ex[i,j]):
    U[i]*=t[j];V[i]*=h[j]
 B=np.zeros((2,3,2))
 for l in range(2):
  z=np.zeros(m)
  for i,j,k,f in pairs:z[j]+=p[l,i]*U[k]*f
  B[l,0,0]=z[0];B[l,0,1]=p[l,-1]+1e-11
  for i in range(1,m):B[l,0,1]+=abs(z[i])*V[i]
  for j in range(2):
   B[l,j+1,0]=z[3-j]/W[j]
   e=p[l,-1]/.26+1e-10
   for i in range(4,m):
    if ex[i,j]:e+=abs(z[i])*ex[i,j]*V[i]/h[j]
   B[l,j+1,1]=e/W[j]
 return B
@njit(cache=True)
def batch(I,n,s,ds,Q,C,W,P):
 L=np.empty_like(I);U=np.empty_like(I);B=np.empty((len(I),2,3,2))
 for h in range(len(I)):
  a,b=I[h];q=Q[a*Q.shape[0]//n,b*Q.shape[1]//n]
  c=np.array([.19+.13*(a+.5)/n,.016+.093*(b+.5)/n,s])
  w=np.array([.065/n,.0465/n,ds])
  B[h]=boxeval(P[q],c,w,C[q],W[q])
  for j in range(2):
   y,e=B[h,j,0]
   left=(y-e-lo[j])*n/wid[j];right=(y+e-lo[j])*n/wid[j]
   if not (-2.**63<=left<=right<2.**63):raise ArithmeticError('invalid grid bounds')
   L[h,j]=max(0,min(n,math.floor(left)))
   U[h,j]=max(0,min(n,math.ceil(right)))
 return L,U,B
def cyc(n,I,L,U):
 count=(U-L).prod(1);s=np.repeat(np.arange(len(I)),count)
 k=np.arange(len(s))-np.repeat(count.cumsum()-count,count);w=(U-L)[s,1]
 dest=(L[s,0]+k//w)*n+L[s,1]+k%w;ids=I[:,0]*n+I[:,1]
 t=np.searchsorted(ids,dest).clip(0,len(ids)-1);ok=ids[t]==dest
 A=csr_matrix((np.ones(ok.sum()),(s[ok],t[ok])),shape=(len(I),)*2)
 _,c=connected_components(A,connection='strong')
 return (np.bincount(c)[c]>1)|(A.diagonal()>0)
def load():
 data=np.load('logs/map.npz');K=data['keys'];D=K[:,3:].max(0)
 Q=np.full(tuple(D),-1,dtype=np.int64)
 for q,k in enumerate(K):
  if np.any(D%k[3:]):raise ArithmeticError()
  h=D//k[3:];a=k[:3]*h
  Q[tuple(slice(i,i+j) for i,j in zip(a,h))]=q
 if Q.min()<0:raise ArithmeticError()
 C,W,P=data['c'],data['w'],data['p']
 if not all(np.isfinite(v).all() for v in (C,W,P)):raise ArithmeticError()
 return Q,C,W,P
def refine(data,l,N,level=9):
 Q,C,W,P=data;s=.97+.19*(l+.5)/N;ds=.095/N
 I=np.indices((64,64)).reshape(2,-1).T
 for j in range(6,level+1):
  n=2**j
  L,U,B=batch(I,n,s,ds,Q[:,:,l*Q.shape[2]//N],C,W,P)
  if not np.isfinite(B).all():raise ArithmeticError()
  mask=cyc(n,I,L,U);I=I[mask]
  if j==level:return I,B[mask],L[mask],U[mask]
  I=(I[:,None,:]*2+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
  I=I[np.lexsort((I[:,1],I[:,0]))]
def det(I,B,n):
 x,r=(lo[:2]+(I+.5)*wid[:2]/n).T
 y,e=B[:,0,0].T;a,b=B[:,0,1].T;u,v=B[:,0,2].T
 t=2*r/x;dt=(.093+.13*t)/n/(x-.065/n)
 return (abs(a-u*t)+b+v*t+dt*(abs(u)+v))*((x+.065/n)/(y-e))**2+1e-8
if __name__=='__main__':
 data=load()
 for l in [0,16,32,63]:
  I,B,L,U=refine(data,l,64);n=512
  x,r=(lo[:2]+(I+.5)*wid[:2]/n).T
  D=det(I,B,n)
  print(l,len(I),I.min(0),I.max(0))
  for j in range(3,11):
   h=(r>=j*.01)&(r<(j+1)*.01)
   if h.any():print(j,np.round([x[h].min(),x[h].max(),D[h].max(),B[h,1,0,0].min(),B[h,1,0,0].max()],5))

