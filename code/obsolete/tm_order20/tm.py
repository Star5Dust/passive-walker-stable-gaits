import os
for k in ('OPENBLAS','OMP','MKL','NUMBA'):os.environ[k+'_NUM_THREADS']='1'
import numpy as np,time,sys,itertools,math
from numba import njit
d=int(sys.argv[1]); dim=int(sys.argv[2])
ex=np.array([p for i in range(d+1) for p in itertools.product(range(i+1),repeat=dim) if sum(p)==i],dtype=np.int64)
m=len(ex); idx={tuple(p):i for i,p in enumerate(ex)}
deg=ex.sum(1); ends=np.searchsorted(deg,np.arange(d+1),side='right')
dest=np.array([idx.get(tuple(a+b),-1) for a in ex for b in ex if sum(a+b)<=d])
size=m+d+2
N=20;dt=.125
@njit
def norm(a):
 s=0.
 for j in range(m,size):s+=a[j]
 return s*1.00000000000001
@njit
def finish(a,e):
 for j in range(m,size):a[j]=0.
 for i in range(m):a[m+deg[i]]+=abs(a[i])
 a[-1]=(e+1.e-290)*1.00000000001
 return a
@njit
def const(x):
 a=np.zeros(size);a[0]=x
 return finish(a,0.)
@njit
def add(a,b,f=1.):
 c=a+f*b
 return finish(c,a[-1]+abs(f)*b[-1]+2.4e-16*(norm(a)+abs(f)*norm(b)))
@njit
def scale(a,f):
 return finish(a*f,abs(f)*(a[-1]+2.4e-16*norm(a)))
@njit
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
@njit
def mul(a,b):
 c=np.zeros(size);e,r=muladd(c,a,b)
 return finish(c,e+(2**d+1)*1.13e-16*r)
@njit
def conv(Y,i,j,n):
 c=np.zeros(size);e=r=0.
 for k in range(n+1):
  u,v=muladd(c,Y[k,i],Y[n-k,j]);e+=u;r+=v
 return finish(c,e+((n+1)*2**d+1)*1.13e-16*r)
@njit
def low(a):return a[0]-((np.sum(a[m+1:])*1.00000001+1.e-14))
@njit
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
 y[-1]=res/(1.99*z if sqrt and res<.01*z*z else z)*1.000001
 return y
@njit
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
@njit
def init(x,r,s):
 a=mul(x,s);A=mul(a,a)
 g=mul(const(.018),solve(mul(s,s),x));g[-1]+=1.e-16
 z=add(const(1.),g,-1.)
 Y=np.zeros((N+1,11,size))
 y=Y[0];y[0]=const(1.);y[2]=const(2.)
 y[4]=trig(A,z,False);y[5]=trig(A,z,True)
 y[6]=trig(A,y[2],False);y[7]=trig(A,y[2],True)
 y[1]=scale(solve(scale(add(r,y[5]),2.),x,True),-1.)
 y[3]=mul(y[1],mul(A,y[7]))
 return Y,A,g
@njit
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
@njit
def tail(Y,A):
 a=math.sqrt(norm(A))*1.00001
 w=a*norm(Y[0,1])+dt+.00001
 v=a*norm(Y[0,3])+dt*(2+w*w)+.00001
 # physical derivatives majorants w,v,sin/cos theta, sin/cos phi
 u=np.zeros((N+2,4));u[0,0]=w;u[0,1]=v;u[0,2:]=1.
 for n in range(N+1):
  h=p=q=0.
  for i in range(n+1):
   h+=(1+w*w if i==0 else 3*u[i,2])*u[n-i,3]
   p+=u[i,0]*u[n-i,2];q+=u[i,1]*u[n-i,3]
  u[n+1,0]=u[n,2]/(n+1);u[n+1,1]=(h+u[n,2])/(n+1)
  u[n+1,2]=p/(n+1);u[n+1,3]=q/(n+1)
 W,V,S,P=u[N+1]
 return np.array([10*u[N,0]/(N+1),10*W,10*u[N,1]/(N+1),10*V,10*S,100*S,10*P,100*P])*dt**(N+1)*1.001
@njit
def ev(Y,i,t,R):
 y=Y[N,i]
 for k in range(N-1,-1,-1):y=add(Y[k,i],mul(y,t))
 y[-1]+=R[i]*1.001
 return y
@njit
def height(Y,t,R):return add(ev(Y,2,t,R),ev(Y,0,t,R),-2.)
@njit
def step(Y,R):
 for i in range(8):
  y=Y[N,i]
  for k in range(N-1,-1,-1):y=add(Y[k,i],y,dt)
  y[-1]+=R[i]*1.001
  Y[0,i]=y
@njit
def interval(Y,R,i,l,h):
 # midpoint and uniform derivative bound via coefficients
 t=(l+h)*.5
 y=Y[N,i];b=0.
 for k in range(N-1,-1,-1):
  b=b*dt+(k+1)*norm(Y[k+1,i])
  y=add(Y[k,i],y,t)
 y[-1]+=1.001*(R[i]+b*(h-l)*.5)
 return y
@njit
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
@njit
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
    t=add(t,height(Y,t,R),-1./slope);t[-1]=0.
   if not norm(t)<dt:raise ValueError('window')
   res=norm(height(Y,t,R))/low(D)*1.00001
   if not norm(t)+res<dt-1.e-12:raise ValueError('res')
   t[-1]=res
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
  v=finish(v,1.e-15);a.append(v)
 return a
def run(c,w):return model(*box(c,w))
if __name__=='__main__' and sys.argv[3]=='test':
 for i in range(10):
  t=time.perf_counter()
  try:
   b,X,L,*info=run([.24563,.09703,.606],[.02/2**i,.01/2**i,.04/2**i])
   print(i,b[0],L[0],b[-1],X[-1],L[-1],info,time.perf_counter()-t)
  except ValueError as e:print(i,e,time.perf_counter()-t)

