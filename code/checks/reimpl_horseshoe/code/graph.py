import numpy as np
from math import factorial
s=(28/18)**(1/3)
g=.028
data=np.load('logs/map.npy')
def valid_map(a):
 return (a.shape==(3432,23) and np.isfinite(a).all() and
         (a[:,2:4]>0).all() and (a[:,-1]>=0).all())
if not valid_map(data):raise ArithmeticError('map widths or remainders')
ij=[(i,k-i) for k in range(5) for i in range(k+1)]
def sin(x):
 t=x*0
 for i in range(8,-1,-1):t=t*x*x+(-1)**i/factorial(2*i+1)
 return t*x
def H(y,E):
 u=y*s
 return E+1000*2*sin(u)*sin(g)/s**2-sin(2*u)**2*(E+2000*sin((u+g)/2)**2/s**2)
def power(x,k):
 t=1.
 for _ in range(k):t=t*x
 return t
def bounds(i,j,n):
 p=data[i//n*78+j//n]
 x=.19+(i+.5)*.003/n;r=.016+(j+.5)*.0012/n
 a=.0015/n;b=.0006/n
 u=(x-p[:,0])/(2*p[:,2]);v=(r-p[:,1])/(2*p[:,3])
 y=x*0;w=p[:,-1].copy()
 for k,(l,m) in enumerate(ij):
  c=p[:,7+k];y+=c*power(u,l)*power(v,m)
  w+=abs(c)*(power(abs(u)+.5/n,l)*power(abs(v)+.5/n,m)-power(abs(u),l)*power(abs(v),m))
 lo=np.maximum(.1899999999,y-w-1e-10);hi=np.minimum(.3200000001,y+w+1e-10)
 qlo=H(hi,1000*(x-a)**2*(r-b))/(1000*hi**2)
 qhi=H(lo,1000*(x+a)**2*(r+b))/(1000*lo**2)
 # if H negative use zero as upper bound
 qhi=np.maximum(qhi,0.)
 return x,r,lo,hi,qlo-1e-8,qhi+1e-8
def graph():
 if np.max(np.sum(abs(data[:,7:]),axis=1))>=.99:raise ArithmeticError('input')
 n=1;i,j=np.indices((44,78)).reshape(2,-1)
 while True:
  x,r,lo,hi,l,h=bounds(i,j,n)
  ok=(lo<=hi)&(l<=.109)&(h>=.016)&(x-.0015/n<=.320000001)&(r-.0006/n<=.109000001)
  i,j,x,r,lo,hi,l,h=[z[ok] for z in (i,j,x,r,lo,hi,l,h)]
  # compressed grid, edges to all overlapping targets
  z=i*(78*n)+j
  order=z.argsort()
  z=z[order]
  a,b,c,d=[np.floor((t-o)*n/k).astype(int) for t,o,k in [(lo-1e-11,.19,.003),(hi+1e-11,.19,.003),(l-1e-11,.016,.0012),(h+1e-11,.016,.0012)]]
  src=[];dst=[]
  for t in range(max(b-a)+1):
   f=np.flatnonzero(b-a>=t)
   st=np.searchsorted(z,(a[f]+t)*(78*n)+np.maximum(c[f],0))
   en=np.searchsorted(z,(a[f]+t)*(78*n)+np.minimum(d[f]+1,78*n))
   cnt=en-st
   src.append(np.repeat(f,cnt));dst.append(order[np.repeat(st-cnt.cumsum()+cnt,cnt)+np.arange(cnt.sum())])
  u=np.concatenate(src);v=np.concatenate(dst)
  while True:
   mask=(np.bincount(u,minlength=len(i))>0)&(np.bincount(v,minlength=len(i))>0)
   keep=mask[u]&mask[v]
   if keep.all():break
   u=u[keep];v=v[keep]
  i=i[mask];j=j[mask];x=x[mask];r=r[mask]
  print(n,len(i),len(u),min(x),max(x),min(r),max(r))
  if n==128:
   idx=mask.cumsum()-1
   return i,j,x,r,idx[u],idx[v],n
  n*=2
  i=np.repeat(i*2,4)+np.tile([0,0,1,1],len(i));j=np.repeat(j*2,4)+np.tile([0,1,0,1],len(j))
if __name__=='__main__':
 import time
 start=time.perf_counter()
 i,j,x,r,u,v,n=graph()
 np.savez('logs/graph.npz',i=i,j=j,x=x,r=r,u=u,v=v,n=n)
 print(time.perf_counter()-start)

