import time,sys
start=time.perf_counter()
sys.path[:0]=['snapshot/code','snapshot/p4code']
import numpy as np
from scipy.optimize import root
from scipy.interpolate import RectBivariateSpline
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def scale(g):return np.array([(g/.018)**(1/3),1.])
def aw(x,g):
 a,r=np.moveaxis(x*scale(g),-1,0)
 return np.stack([a,-np.sqrt(2*(r*a*a+1-np.cos(a-g)))],-1)
def ar(x,g):
 a,w=np.moveaxis(x,-1,0)
 return np.stack([a,(w*w/2+np.cos(a-g)-1)/a**2],-1)/scale(g)
def flow(X,g,dt=.05):
 a,w=aw(X,g).T
 y=np.array([a,w,2*a,(1-np.cos(2*a))*w])
 def F(y):
  a,w,p,v=y;s=np.sin(a-g)
  return np.array([w,s,v,s+(w*w-np.cos(a-g))*np.sin(p)])
 def step(y,d):
  k=F(y);l=F(y+d*.5*k);m=F(y+d*.5*l)
  return y+d/6*(k+2*l+2*m+F(y+d*m))
 b=np.zeros_like(a);T=b.copy();H=b.copy();D=b.copy();M=b.copy()
 for j in range(int(6/dt)):
  z=step(y,dt);h=y[2]-2*y[0];k=z[2]-2*z[0]
  M=np.minimum(M,np.where(T==0,k,0))
  mask=(h*k<=0)&(T==0)&(j>0)
  if mask.any():
   t=dt/2
   for _ in range(4):
    u=step(y[:,mask],t);v=u[3]-2*u[1];t=t-(u[2]-2*u[0])/v
   I=np.where(mask)[0];L=v>0
   D[I[~L]]=v[~L];b[I[L]]=-u[0,L];T[I[L]]=dt*j+t[L];H[I[L]]=v[L]
  if T.min()>0:break
  y=z
 return np.array([b/scale(g)[0],T,H,D,M])
if __name__=='__main__' and sys.argv[1]=='probe':
 for g in [.004,.006,.008,.01,.014,.018,.024]:
  for r in [.04,.1]:
   def fun(x):
    a,e=x;b=flow(np.array([x]),g)[0,0]*scale(g)[0]
    return [b/scale(g)[0]-a,(np.cos(b-g)-1+np.cos(2*b)**2*(e*scale(g)[1]*b*b+1-np.cos(b+g)))/b**2/scale(g)[1]-e]
   z=root(fun,[.25,r]);print(g,z.x,z.success)
  Z=flow(np.mgrid[.18:.34:17j,.016:.108:51j].reshape(2,-1).T,g)
  print(Z.min(1),Z.max(1))
lo=np.array([.19,.016]);hi=np.array([.32,.109])
def model(g,report=False):
 x,y=np.mgrid[.19:.32:21j,.016:.109:81j]
 z=flow(np.stack([x.ravel(),y.ravel()],1),g,.032)
 if report:print('event',g,*z.min(1),*z.max(1))
 assert z[1].min()>0
 f=RectBivariateSpline(x[:,0],y[0],z[0].reshape(x.shape))
 def P(X):
  b=f.ev(*X.T);a,r=(X*scale(g)).T;B=b*scale(g)[0]
  return np.c_[b,(np.cos(B-g)-1+np.cos(2*B)**2*(r*a*a+1-np.cos(B+g)))/B**2]
 return P
def graph(P,n,I,pad=.12):
 d=(hi-lo)/n
 K,idx=np.unique((I[:,0]*(n+1)+I[:,1])[:,None]+[0,1,n+1,n+2],return_inverse=True)
 X=lo+d*np.c_[K//(n+1),K%(n+1)]
 Z=np.stack([((p(X)-lo)/d)[idx.reshape(-1,4)] for p in P])
 L=np.floor(Z.min((0,2))-pad).astype(int).clip(0,n)
 U=np.ceil(Z.max((0,2))+pad).astype(int).clip(0,n)
 return L,U
def core(n,L,U):
 a,b=L.T;c,d=U.T;K=np.ones(n*n,bool)
 while True:
  S=np.pad(K.reshape(n,n),((1,0),(1,0))).cumsum(0).cumsum(1)
  J=K&(S[c,d]+S[a,b]>S[a,d]+S[c,b])
  F=np.zeros_like(S)
  for i,j,s in [(a,b,1),(a,d,-1),(c,b,-1),(c,d,1)]:np.add.at(F,(i[J],j[J]),s)
  J&=(F.cumsum(0).cumsum(1)[:-1,:-1].ravel()>0)
  if np.array_equal(J,K):return J
  K=J
def scc(g,n=64,end=4096,verbose=True,exact=None):
 P=model(g);I=np.indices((n,n)).reshape(2,-1).T
 while True:
  if n>=131072 and exact is not None:P=exact
  L,U=graph([P],n,I)
  m=(U-L).prod(1);s=np.repeat(np.arange(len(m)),m)
  k=np.arange(len(s))-np.repeat(m.cumsum()-m,m);w=(U-L)[s,1]
  dest=(L[s,0]+k//w)*n+L[s,1]+k%w;ids=I[:,0]*n+I[:,1]
  t=np.searchsorted(ids,dest).clip(0,len(ids)-1);ok=ids[t]==dest
  A=csr_matrix((np.ones(ok.sum()),(s[ok],t[ok])),shape=(len(I),)*2)
  _,c=connected_components(A,connection='strong')
  keep=(np.bincount(c)[c]>1)|(A.diagonal()>0)
  if verbose:print(n,len(I),keep.sum())
  I=I[keep]
  if n>=end:
   Z=lo+(I+.5)*(hi-lo)/n
   if verbose:
    for j in np.unique(c[keep]):
     Y=Z[c[keep]==j]
     if len(Y)>2:print(len(Y),Y.min(0),Y.max(0))
   return Z,P
  I=(2*I[:,None,:]+[[0,0],[0,1],[1,0],[1,1]]).reshape(-1,2);n*=2;I=I[np.argsort(I[:,0]*n+I[:,1])]
if __name__=='__main__' and sys.argv[1]=='grid':
 n=int(sys.argv[2]);I=np.indices((n,n)).reshape(2,-1).T
 G=np.linspace(.004,.024,81);p=model(G[0],True)
 for j,g in enumerate(G[1:]):
  q=model(g,True)
  if j%2==0:first=p
  else:
   K=I[core(n,*graph([first,p,q],n,I))]
   print('slab',round(g-.0005,6),round(g,6),len(K),*K.min(0),*(n-1-K.max(0)))
  p=q
 for g in [.004,.006,.008]:print(g);scc(g)
 print('seconds',time.perf_counter()-start)
