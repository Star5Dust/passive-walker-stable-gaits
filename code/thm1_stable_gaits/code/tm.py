import os
for k in ('OPENBLAS','OMP','MKL','NUMBA'):os.environ[k+'_NUM_THREADS']='1'
import numpy as np,time,sys,itertools,math
from numba import njit
d=4;dim=3
ex=np.array([p for i in range(d+1) for p in itertools.product(range(i+1),repeat=dim) if sum(p)==i],dtype=np.int64)
m=len(ex); idx={tuple(p):i for i,p in enumerate(ex)}
deg=ex.sum(1); ends=np.searchsorted(deg,np.arange(d+1),side='right')
dest=np.array([idx.get(tuple(a+b),-1) for a in ex for b in ex if sum(a+b)<=d])
size=m+d+2
N=17;dt=.125
@njit(cache=True)
def norm(a):
 s=0.
 for j in range(m,size):s+=a[j]
 v=s*1.00000000000001
 if not math.isfinite(v):raise ValueError('nonfinite norm')
 return v
@njit(cache=True)
def finish(a,e):
 for j in range(m,size):a[j]=0.
 for i in range(m):a[m+deg[i]]+=abs(a[i])
 a[-1]=(e+1.e-290)*1.00000000001
 for j in range(m,size):
  if not math.isfinite(a[j]):raise ValueError('nonfinite mass or remainder')
 return a
@njit(cache=True)
def const(x):
 a=np.zeros(size);a[0]=x
 return finish(a,0.)
@njit(cache=True)
def add(a,b,f=1.):
 c=a+f*b
 return finish(c,a[-1]+abs(f)*b[-1]+4.e-16*(norm(a)+abs(f)*norm(b)))
@njit(cache=True)
def scale(a,f):
 return finish(a*f,abs(f)*(a[-1]+4.e-16*norm(a)))
@njit(cache=True)
def muladd(c,a,b):
 k=0
 for i in range(m):
  for j in range(ends[d-deg[i]]):
   c[dest[k]]+=a[i]*b[j];k+=1
 tail=0.;z=0.
 for i in range(1,d+1):
  z+=b[m+d+1-i];tail+=a[m+i]*z
 na=norm(a);nb=norm(b)
 return tail+a[-1]*nb+b[-1]*na,na*nb
@njit(cache=True)
def mul(a,b):
 c=np.zeros(size);e,r=muladd(c,a,b)
 return finish(c,e+(2**d+1)*1.13e-16*r)
@njit(cache=True)
def conv(Y,i,j,n):
 c=np.zeros(size);e=r=0.
 for k in range(n+1):
  u,v=muladd(c,Y[k,i],Y[n-k,j]);e+=u;r+=v
 return finish(c,e+((n+1)*2**d+1)*1.13e-16*r)
@njit(cache=True)
def low(a):
 v=a[0]-((np.sum(a[m+1:])*1.00000001+1.e-14))
 if not math.isfinite(v):raise ValueError('nonfinite lower bound')
 return v
@njit(cache=True)
def solve(a,b,sqrt=False):
 # a / b or sqrt(a)
 y=const(math.sqrt(a[0]) if sqrt else a[0]/b[0])
 for i in range(d+1):
  res=add(a,mul(y,y if sqrt else b),-1.)
  y=add(y,res,1./(2*y[0] if sqrt else b[0]))
  y[-1]=0.
 z=low(y) if sqrt else low(b)
 if not z>0:raise ValueError('denominator')
 res=norm(add(a,mul(y,y if sqrt else b),-1.))
 if sqrt and not math.isfinite(.009*z*z):raise ValueError('nonfinite sqrt bound')
 if sqrt and not res<.009*z*z:raise ValueError('sqrt residual')
 y[-1]=res/(1.99*z if sqrt else z)*1.000001
 if not math.isfinite(y[-1]):raise ValueError('nonfinite quotient')
 return y
@njit(cache=True)
def trig(A,z,cosc):
 # sin(az)/a or (1-cos(az))/a^2
 q=mul(z,z);t=mul(A,q)
 if not norm(t)<1:raise ValueError('trig')
 y=const(0.)
 for i in range(10,-1,-1):
  f=1.
  for j in range(2,2*i+2+int(cosc)):f/=j
  y=add(const(f),mul(y,t),-1.)
  y[-1]+=5.e-15*f
 y[-1]+=1.e-21
 return mul(q if cosc else z,y)
@njit(cache=True)
def init(x,r,s):
 a=mul(x,s);A=mul(a,a)
 g0=const(.018);g0[-1]=1.e-17
 g=mul(g0,solve(mul(s,s),x))
 z=add(const(1.),g,-1.)
 Y=np.zeros((N+1,11,size))
 y=Y[0];y[0]=const(1.);y[2]=const(2.)
 y[4]=trig(A,z,False);y[5]=trig(A,z,True)
 y[6]=trig(A,y[2],False);y[7]=trig(A,y[2],True)
 y[1]=scale(solve(scale(add(r,y[5]),2.),x,True),-1.)
 y[3]=mul(y[1],mul(A,y[7]))
 return Y,A,g
@njit(cache=True)
def series(Y,A,r):
 for k in range(N):
  y=Y[k];u=Y[k+1];o=const(1. if k==0 else 0.)
  y[8]=add(o,mul(A,y[5]),-1.)
  y[9]=add(o,mul(A,y[7]),-1.)
  y[10]=add(mul(A,add(scale(y[5],3.),r,2. if k==0 else 0.)),o,-1.)
  f=1./(k+1)
  u[0]=scale(y[1],f);u[1]=scale(y[4],f)
  u[2]=scale(y[3],f);u[3]=scale(add(y[4],conv(Y,10,6,k)),f)
  u[4]=scale(conv(Y,1,8,k),f);u[5]=scale(conv(Y,1,4,k),f)
  u[6]=scale(conv(Y,3,9,k),f);u[7]=scale(conv(Y,3,6,k),f)
@njit(cache=True)
def tail(Y,A):
 for value in Y.flat:
  if not math.isfinite(value):raise ValueError('nonfinite Y')
 # weighted series masses through N, auxiliary variables through N-1
 a=norm(A)
 M=np.zeros((N+1,11))
 for k in range(N+1):
  for j in range(11):M[k,j]=norm(Y[k,j])*dt**k
 M[N,8]=a*M[N,5];M[N,9]=a*M[N,7];M[N,10]=3*a*M[N,5]
 if not (a<.2 and np.max(np.sum(M,axis=0))<6):raise ValueError('mass')
 B=max(M[N,1],M[N,4],M[N,3])
 for i,j in ((10,6),(1,8),(1,4),(3,9),(3,6)):
  v=M[N,4] if i==10 else 0.
  for l in range(N+1):
   for k in range(N-l,N+1):v+=M[l,i]*M[k,j]
  B=max(B,v)
 e=2*dt*B/(N+1)+1e-240
 if not e<.001:raise ValueError('tail')
 return np.full(8,e)
@njit(cache=True)
def ev(Y,i,t,R):
 y=Y[N,i]
 for k in range(N-1,-1,-1):y=add(Y[k,i],mul(y,t))
 y[-1]+=R[i]*1.001
 return y
@njit(cache=True)
def height(Y,t,R):return add(ev(Y,2,t,R),ev(Y,0,t,R),-2.)
@njit(cache=True)
def step(Y,R):
 for i in range(8):
  y=Y[N,i]
  for k in range(N-1,-1,-1):y=add(Y[k,i],y,dt)
  y[-1]+=R[i]*1.001
  Y[0,i]=y
@njit(cache=True)
def interval(Y,R,i,l,h):
 # midpoint and uniform derivative bound via coefficients
 t=(l+h)*.5
 y=Y[N,i];b=0.
 for k in range(N-1,-1,-1):
  b=b*dt+(k+1)*norm(Y[k+1,i])
  y=add(Y[k,i],y,t)
 y[-1]+=1.001*(R[i]+b*(h-l)*.5)
 return y
@njit(cache=True)
def check(Y,R,phase,margin,up):
 for j in range(8):
  l=j/64.;h=l+1/64.
  H=add(interval(Y,R,2,l,h),interval(Y,R,0,l,h),-2.)
  D=add(interval(Y,R,3,l,h),interval(Y,R,1,l,h),-2.)
  if phase==0:
   if low(H)>0:phase=1
   elif low(D)>0:
    margin=min(margin,low(D));continue
   else:raise ValueError('start')
  if phase==1:
   if low(H)>0:
    margin=min(margin,low(H));continue
   phase=2
  if phase==2:
   if low(scale(H,-1.))>0:phase=3
   elif low(scale(D,-1.))>0:
    margin=min(margin,low(scale(D,-1.)));continue
   else:raise ValueError('down')
  if phase==3:
   if low(scale(H,-1.))>0:
    margin=min(margin,low(scale(H,-1.)));continue
   phase=4
  if not low(D)>0:raise ValueError('up')
  up=min(up,low(D))
 return phase,margin,up
@njit(cache=True)
def model(x,r,s):
 Y,A,g=init(x,r,s)
 phase=0;mar=up=100.
 for it in range(44):
  series(Y,A,r);R=tail(Y,A)
  phase,mar,up=check(Y,R,phase,mar,up)
  if phase==4 and low(height(Y,const(dt),R))>0:
   D=add(interval(Y,R,3,-dt,dt),interval(Y,R,1,-dt,dt),-2.)
   if not low(D)>0:raise ValueError('D')
   t=const(0.)
   for j in range(d+6):
    slope=ev(Y,3,t,R)[0]-2*ev(Y,1,t,R)[0]
    if not math.isfinite(slope):raise ValueError('nonfinite slope')
    t=add(t,height(Y,t,R),-1./slope);t[-1]=0.
   if not norm(t)<dt:raise ValueError('window')
   if not (math.isfinite(slope) and slope>0):raise ValueError('invalid root slope')
   res=2.1*norm(height(Y,t,R))/slope+1e-18
   if not (math.isfinite(res) and res>=0):raise ValueError('invalid root radius')
   if not norm(t)+res<dt-1.e-12:raise ValueError('res')
   t[-1]=res
   der=add(ev(Y,3,t,R),ev(Y,1,t,R),-2.)
   if not norm(add(der,const(-slope)))<.49*slope:raise ValueError('root')
   z=scale(ev(Y,0,t,R),-1.)
   b=mul(mul(x,s),z)
   X=mul(x,z)
   L=add(r,mul(trig(A,z,False),trig(A,g,False)),2.)
   q=trig(A,scale(z,2.),False)
   L=add(L,mul(mul(A,mul(q,q)),add(r,trig(A,add(z,g),True))),-1.)
   return b,X,solve(L,mul(z,z)),mar,min(up,low(D)),res,it
  step(Y,R)
 raise ValueError('time')
def box(c,w):
 a=[]
 for i in range(3):
  v=np.zeros(size);v[0]=c[i]
  if i<dim:v[idx[tuple(int(i==j) for j in range(dim))]]=w[i]
  v=finish(v,0.);a.append(v)
 return a
def run(c,w):return model(*box(c,w))
