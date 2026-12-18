import numpy as np
from numba import njit
D=4
ij=[(i,k-i) for k in range(D+1) for i in range(k+1)]
L=len(ij)
tab=np.array([[ij.index((i+a,j+b)) if i+j+a+b<=D else L for a,b in ij] for i,j in ij])
H=.125
N=19
@njit
def norm(a):
 z=0.
 for v in a:z+=abs(v)
 return z
@njit
def con(x):
 a=np.zeros(L+1);a[0]=x
 return a
@njit
def add(a,b):
 c=a+b;c[L]+=1e-14*(norm(a)+norm(b))+1e-280
 return c
@njit
def scale(a,x):
 c=a*x;c[L]=abs(c[L])+1e-14*norm(c)+1e-280
 return c
@njit
def prodacc(c,a,b):
 # c += a*b
 for i in range(L):
  for j in range(L):
   k=tab[i,j];v=a[i]*b[j]
   c[k]+=abs(v) if k==L else v
 c[L]+=a[L]*norm(b)+b[L]*norm(a)+1e-13*(norm(c)+norm(a)*norm(b))+1e-280
@njit
def mul(a,b):
 c=con(0.);prodacc(c,a,b)
 return c
@njit
def elementary(a,kind):
 # sin, cos, sqrt around constant
 x=a[0];b=a.copy();b[0]=0
 if kind==2:
  if x<=0:raise ValueError('sqrt')
  b=scale(b,1/x)
  if norm(b)>.15:raise ValueError('series')
  v=np.sqrt(x);c=con(v);c[L]=1e-14*v
  p=c.copy()
  for k in range(1,21):
   p=scale(mul(p,b),(1.5-k)/k);c=add(c,p)
  c[L]+=1e-16*v
  return c
 if norm(a)>1:raise ValueError('trig')
 c=con(0.);p=con(1.)
 for k in range(21):
  if k%2!=kind:c=add(c,scale(p,1.-2*((k//2)%2)))
  p=scale(mul(p,a),1./(k+1))
 c[L]+=1e-18
 return c
@njit
def init(x,r,dx,dr,s):
 a=con(x);a[2]=dx;a=scale(a,s);a[L]+=1e-14
 g=con(.028);g[L]=2e-15
 u=add(a,scale(g,-1.));e=mul(rpoly(r,dr),mul(a,a))
 f=scale(a,2.)
 c=elementary(u,1)
 w=scale(elementary(scale(add(e,add(con(1.),scale(c,-1.))),2.),2),-1.)
 y=np.zeros((8,L+1))
 y[0]=a;y[1]=w;y[2]=elementary(u,0);y[3]=c;y[4]=f
 y[5]=mul(w,add(con(1.),scale(elementary(f,1),-1.)))
 y[6]=elementary(f,0);y[7]=elementary(f,1)
 return y,add(con(2.),scale(e,2.))
@njit
def rpoly(r,dr):
 a=con(r);a[1]=dr
 return a
# y = theta,w,sin u,cos u,phi,v,sin phi,cos phi
A=np.array([3,2,6,7,6])
B=np.array([1,1,3,5,5])
J=np.array([2,3,5,6,7])
F=np.array([1.,-1.,-3.,1.,-1.])
@njit
def series(y,e):
 t=np.zeros((N+1,8,L+1));t[0]=y
 for k in range(N):
  z=t[k+1]
  z[0]=t[k,1];z[1]=t[k,2];z[4]=t[k,5]
  for l in range(5):
   p=J[l]
   for i in range(k+1):prodacc(z[p],t[i,A[l]],t[k-i,B[l]])
   z[p]=scale(z[p],F[l])
  z[5]=add(z[5],t[k,2]);prodacc(z[5],e,t[k,6])
  for j in range(8):z[j]=scale(z[j],H/(k+1))
 # bound omitted coefficients in time Wiener norm by contraction
 m=np.zeros((N+1,8))
 for i in range(N+1):
  for j in range(8):m[i,j]=norm(t[i,j])
 M=np.sum(m,axis=0)
 R=max(m[N,1],m[N,2],m[N,5])
 for l in range(5):
  v=0.
  for i in range(N+1):
   for j in range(N-i,N+1):v+=m[i,A[l]]*m[j,B[l]]
  v*=abs(F[l])
  if l==2:v+=m[N,2]+norm(e)*m[N,6]
  R=max(R,v)
 if np.max(M)>3 or norm(e)>3:raise ValueError('majorant')
 err=2*H/(N+1)*R+1e-250
 if err>.001:raise ValueError('tail')
 return t,err
@njit
def evaluate(t,j,b,err):
 p=t[N,j].copy()
 for i in range(N-1,-1,-1):p=add(mul(p,b),t[i,j])
 p[L]+=err
 return p
@njit
def cross(t,b,err,j):
 return add(evaluate(t,4+j,b,err),scale(evaluate(t,j,b,err),-2.))
@njit
def root(t,err):
 b=con(0.)
 for i in range(6):
  v=cross(t,b,err,1)[0]
  if not np.isfinite(v):raise ArithmeticError('slope')
  if v<.01:return con(0.),-1.
  d=cross(t,b,err,0);d[L]=0
  b=add(b,scale(d,-1/(H*v)));b[L]=0
  if norm(b)>.98:return con(0.),-2.
 res=norm(cross(t,b,err,0))
 rad=2.1*res/(H*v)+1e-20
 if not (np.isfinite(rad) and rad>=0):raise ArithmeticError('radius')
 b[L]=rad
 if norm(b)>.999:return b,-3.
 q=cross(t,b,err,1);q[0]-=v
 if norm(q)>.49*v:return b,-4.
 return b,v
@njit
def run(x,r,dx,dr,s):
 y,e=init(x,r,dx,dr,s)
 phase=0;mar=1.
 for k in range(40):
  t,err=series(y,e)
  if k>=22 and y[5,0]-2*y[1,0]>.05 and abs(y[4,0]-2*y[0,0])<.08*(y[5,0]-2*y[1,0]):
   b,v=root(t,err)
   if v>0 and phase==3:
    # cover both time directions at last node
    if cross(t,con(0.),err,1)[0]-norm(cross(t,rpoly2(0.,1.),err,1)[1:])>.001:
     ans=scale(evaluate(t,0,b,err),-1/s);ans[L]+=1e-14
     if not (np.isfinite(ans).all() and np.isfinite(v) and np.isfinite(mar)):
      raise ArithmeticError('nonfinite model')
     return ans,v,k,mar
  for i in range(8):
   b=rpoly2((i+.5)/8,.0625)
   h=cross(t,b,err,0);v1=cross(t,b,err,1)
   hp=h[0]-norm(h[1:]);hn=-h[0]-norm(h[1:])
   vp=v1[0]-norm(v1[1:]);vn=-v1[0]-norm(v1[1:])
   if phase==0 and hp>.00001:phase=1
   if phase==1 and hn>.00001:phase=2
   if phase==2 and vp>.00001:phase=3
   m=vp if phase==0 else (max(hp,vn) if phase==1 else (hn if phase==2 else vp))
   if m<.000001:return con(0.),-10.-phase,k,m
   mar=min(mar,m)
  for j in range(8):y[j]=evaluate(t,j,con(1.),err)
 return con(0.),-20.,40,0.
@njit
def rpoly2(x,e):
 b=con(x);b[L]=e
 return b

