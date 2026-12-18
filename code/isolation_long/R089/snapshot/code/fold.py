import numpy as np,wk
from numba import njit
from scipy.integrate._ivp.dop853_coefficients import A,B
from test import saddle
import time
@njit
def step(y,g,h):
 K=np.empty((12,16));z=y.copy()
 for i in range(12):
  z[:]=y
  for j in range(i):
   for k in range(16):z[k]+=h*A[i,j]*K[j,k]
  wk.rhs(z,g,K[i])
 z[:]=y
 for j in range(12):
  for k in range(16):z[k]+=h*B[j]*K[j,k]
 return z
@njit
def batch(X,g,dt):
 Y=X.copy();J=np.empty((len(X),2,3));diag=np.empty((len(X),5))
 for i in range(len(X)):
  a,w=X[i];c=np.cos(2*a);y=np.zeros(16)
  y[0]=a;y[1]=w;y[2]=2*a;y[3]=(1-c)*w;y[4]=1;y[6]=2;y[7]=2*np.sin(2*a)*w;y[9]=1;y[11]=1-c
  diag[i,4]=9
  for j in range(1000):
   u=step(y,g,dt)
   if y[2]>2*y[0] and u[2]<2*u[0]:
    t=dt/2
    for _ in range(5):
     q=step(y,g,t);t-=(q[2]-2*q[0])/(q[3]-2*q[1])
    diag[i,4]=q[0]
   if u[0]<0 and u[2]>2*u[0] and y[2]<2*y[0]:break
   y=u
  assert j<999
  t=dt
  for r in range(5):
   u=step(y,g,t);hd=u[3]-2*u[1];t-=(u[2]-2*u[0])/hd
  a,w=u[:2];c=np.cos(2*a);Y[i,0]=-a;Y[i,1]=w*c
  diag[i,0]=j*dt+t;diag[i,1]=hd;diag[i,2]=w;diag[i,3]=u[2]-2*a
  for k in range(3):
   v=u[4+4*k:8+4*k];T=(2*v[0]-v[2])/hd;b=v[0]+w*T
   J[i,0,k]=-b;J[i,1,k]=c*(v[1]+np.sin(a-g)*T)-2*np.sin(2*a)*w*b
 return Y,J,diag
def seed(n,g):
 p,l,V=saddle(g,n)
 # choose excursion whose return approaches the saddle after two more cycles
 best=1
 for s in np.linspace(.00004,.00028,81):
  X=[p+s*V[:,0]]
  for k in range(16*n):X.append(wk.itn(X[-1],g,1)[1])
  X=np.array(X);i=np.argmin(X[::n,0]) if n==1 else np.argmax(X[::n,0])
  for j in range(6,14):
   if (X[j*n,0]-p[0])*(2*n-3)<.004:continue
   d=abs(X[(j+2)*n]-p).max()
   if d<best:best=d;Z=X[:(j+2)*n+1]
 return Z
def solve(n,g,Z,L,R,dt):
 p,l,V=saddle(g,n);P=np.array([p,wk.itn(p,g,1)[1]])[:n]
 X=np.vstack([P,np.tile(P,(L,1)),Z,np.tile(np.roll(P,-1,0),(R,1))])
 N=len(X);m=2*N;idx=np.r_[np.arange(1,n),0,np.arange(n+1,N)]
 z=np.r_[X.ravel(),g];v=None
 def mat(z):
  x=z[:-1].reshape(-1,2);g=z[-1];y,J,D=batch(x,g,dt)
  H=np.zeros((m,m+1));F=np.zeros(m)
  F[:-2]=(y[:-1]-x[idx]).ravel()
  for i,j in enumerate(idx):
   H[2*i:2*i+2,2*i:2*i+2]=J[i,:,:2];H[2*i:2*i+2,2*j:2*j+2]-=np.eye(2);H[2*i:2*i+2,-1]=J[i,:,2]
  W=np.linalg.inv(V)
  for r,j in [(-2,n),(-1,N-1)]:
   b=W[1 if r==-2 else 0];H[r,2*j:2*j+2]=b;H[r,:2]=-b;F[r]=b@(x[j]-x[0])
  return F,H,J,D
 for it in range(12):
  F,H,J,D=mat(z)
  if v is None:
   v=np.linalg.svd(H[:,:m])[2][-1];k=abs(v).argmax();v/=v[k]
  h=1e-7
  C=(mat(z+np.r_[v*h,0])[1]-mat(z-np.r_[v*h,0])[1])/(2*h)
  M=np.block([[H,np.zeros((m,m))],[C,H[:,:m]],[np.zeros((1,m+1)),np.eye(m)[k:k+1]]])
  f=np.r_[F,H[:,:m]@v,v[k]-1];d=np.linalg.solve(M,-f)
  if abs(d).max()<2e-11:break
  z+=d[:m+1];v+=d[m+1:]
  A1=np.eye(2)
  for j in range(n):A1=J[j,:,:2]@A1
  l,V=np.linalg.eig(A1);V=V[:,np.argsort(-abs(l))]
 U,S,T=np.linalg.svd(H[:,:m]);u=U[:,-1];a=u@C[:,:m]@v;b=u@H[:,-1]
 x=z[:-1].reshape(-1,2);g=z[-1]
 print('fold',n,L,R,dt,it,'g %.16f'%g,'x',x[k//2],k,'res',max(abs(F)),max(abs(f)),'cond',np.linalg.cond(M),'inv',np.linalg.norm(np.linalg.inv(M),np.inf),'a b',a,b,'lambda',l,'tails',x[n]-x[0],x[-1]-x[0],'det',np.linalg.det(J[:,:,:2]).min(),'diag',D.min(0),D.max(0))
 if dt==.04:
  print('p',x[:n]);print('segment',x[(L+1)*n:(L+1)*n+len(Z)],'v',v[k//2*2:k//2*2+2])
  np.savez('logs/fold%d.npz'%n,x=x,v=v,g=g,V=V,k=k)
if __name__=='__main__':
 t=time.time();np.set_printoptions(precision=15)
 for n,g in [(1,.01861),(2,.01842)]:
  Z=seed(n,g);print('seed',Z)
  for L,R,h in [(14,5,.12),(23,8,.08),(29,10,.04)]:solve(n,g,Z,L,R,h)
 print(time.time()-t)

