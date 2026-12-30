import os,sys,time,ctypes
start=time.perf_counter()
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
if os.name=='nt':
 K=ctypes.windll.kernel32
 handle=ctypes.c_void_p(-1); K.SetPriorityClass(handle,0x4000); print(K.GetPriorityClass(handle)); assert K.GetPriorityClass(handle) in (0x4000,0x40)
from pathlib import Path
base_dir=Path(__file__).resolve().parent
(base_dir/'logs').mkdir(exist_ok=True)
os.chdir(base_dir/'logs')
sys.stdout=open('log.txt','w',buffering=1)
sys.stderr=sys.stdout
import atexit
def elapsed():return time.perf_counter()-start
atexit.register(lambda:print('wall seconds',elapsed()))
import numpy as np,csv,itertools
from scipy.integrate import DOP853,solve_ivp
from scipy.fft import dctn
from scipy.optimize import brentq,minimize_scalar
from numpy import sin,cos
np.set_printoptions(precision=16,linewidth=150)
print('below normal, threads 1',sys.version,np.__version__)
def init(x,r,g):
 s=(g/.018)**(1/3);a=x*s;v=-np.sqrt(2*r*a*a+4*sin((a-g)/2)**2)
 return np.array([a,v,2*a,2*sin(a)**2*v])
def rhs(y,g):
 a,v,p,w=y;u=sin(a-g)
 return np.array([v,u,w,u+(v*v-cos(a-g))*sin(p)])
weights=[[(j,c) for j,c in enumerate(row) if c] for row in list(DOP853.A[1:])+[DOP853.B]]
def step(y,g,d):
 k=[rhs(y,g)]
 for row in weights:
  z=y+d*sum(c*k[j] for j,c in row)
  if row is not weights[-1]:k.append(rhs(z,g))
 return z
def land(x,r,g,dt=.08):
 y=init(x,r,g);done=np.zeros(x.shape,bool);base=y.copy()
 for i in range(85):
  z=step(y,g,dt)
  mask=(y[2].real<2*y[0].real)&(z[2].real>=2*z[0].real)&~done
  base[:,mask]=y[:,mask];done|=mask
  if done.all():break
  y[:,~done]=z[:,~done]
 assert done.all()
 d=dt/2
 for i in range(5):
  a,v,p,w=step(base,g,d);d=d-(p-2*a)/(w-2*v)
 assert max(abs(p-2*a))<1e-13 and min((w-2*v).real)>0
 return -a
def reset(x,r,g,b):
 s=(g/.018)**(1/3)
 return np.array([b/s,(cos(2*b)**2*(r*(x*s)**2+2*sin((b+g)/2)**2)-2*sin((b-g)/2)**2)/b**2]).T
def adaptive(x,r,g,tol):
 n=len(x)
 def fun(t,y):return rhs(y.reshape(4,n),g).ravel()
 sol=solve_ivp(fun,(0,5),init(x,r,g).ravel(),method='DOP853',rtol=tol,atol=tol/10,dense_output=True)
 assert sol.success
 b=[]
 for i in range(n):
  a,v,p,w=sol.y[i::n]
  h=(p-2*a).real
  j=np.where((h[:-1]<0)&(h[1:]>=0))[0][0]
  t=brentq(lambda t:(sol.sol(t)[2*n+i]-2*sol.sol(t)[i]).real,sol.t[j],sol.t[j+1],xtol=1e-15)
  a,v,p,w=sol.sol(t)[i::n]
  b.append(-a+v*(p-2*a)/(w-2*v))
 return np.array(b)
def direct(X,dt=.08):
 x,r,g=X.T
 return reset(x,r,g,land(x,r,g,dt) if dt>0 else adaptive(x,r,g,-dt))
def exact(X,dt=.08):
 n=len(X);Z=direct((X[None,:,:]+1e-20j*np.eye(3)[:,None,:]).reshape(-1,3),dt).reshape(3,n,2)
 return Z[0].real,Z.imag.transpose(1,2,0)*1e20
def prod(J):
 M=np.eye(2)
 for m in J:M=m[:,:2]@M
 return M.trace(),np.linalg.det(J[:,:,:2]).prod()
def inp(Y,g):return np.column_stack((Y,np.full(len(Y),g)))
def norm(x):return np.max(abs(x))
def err(Y,F):return (F-np.roll(Y,-1,axis=0)).flatten()
data={}
with open(base_dir.parents[1]/'arcs_prefix/orbits.csv') as f:
 for row in csv.DictReader(f):
  if int(row['period'])>8:break
  data[row['word']]=(np.array([np.fromstring(row[k],sep=' ') for k in ('x','r')]).T,float(row['trace']))
F,J=exact(np.vstack([inp(y,.028) for y,t in data.values()]))
for q in (1,2,4,8):
 errors=[]
 for w,(Y,t) in data.items():
  if len(w)!=q:continue
  tr=prod(J[:q])[0];errors.append((norm(err(Y,F[:q])),abs(tr-t),abs(tr/t-1)))
  F,J=F[q:],J[q:]
 print('check',q,len(errors),'max residual traceAbs traceRel',*np.max(errors,axis=0))
 assert np.max(errors,axis=0)[2]<1e-8
# Chebyshev predictor for landing angle
N=(12,32,13)
u,v,z=[np.cos(np.pi*(np.arange(n)+.5)/n) for n in N]
x,r,g=[a.ravel() for a in np.meshgrid(.25+.03*u,.045*np.exp(.65*v),.0215+.0075*z,indexing='ij')]
C=dctn(land(x,r,g,.1).reshape(N),type=2)/np.prod(N)
C[0]/=2;C[:,0]/=2;C[:,:,0]/=2
from numpy.polynomial.chebyshev import chebder
D=np.zeros((4,*N));D[0]=C
for i in range(3):
 sl=[slice(None)]*3;sl[i]=slice(None,-1);D[i+1][tuple(sl)]=chebder(C,axis=i)
def fast(Y,g):
 x,r=Y.T;s=(g/.018)**(1/3)
 u=(x-.25)/.03;v=np.log(r/.045)/.65;z=(g-.0215)/.0075
 def basis(x,n):return np.cos(np.arccos(x[...,None])*np.arange(n))
 if max(norm(u),norm(v),abs(z))>1:raise ValueError('domain')
 b,dx,dr,dg=np.einsum('aij,ki,kj->ak',D@basis(np.asarray(z),N[2]),basis(u,N[0]),basis(v,N[1]))
 B=np.array([dx/.03,dr/(.65*r),dg/.0075]).T
 F=reset(x,r,g,b)
 a=cos(2*b)**2;E=r*(x*s)**2+2*sin((b+g)/2)**2
 db=(-2*sin(4*b)*E+a*sin(b+g)-sin(b-g)-2*b*F[:,1])/b**2
 J=np.empty((len(Y),2,3));J[:,0]=B/s;J[:,0,2]-=F[:,0]/(3*g)
 J[:,1]=db[:,None]*B+np.array([2*a*r*x*s*s,a*(x*s)**2,a*(2*r*(x*s)**2/(3*g)+sin(b+g))+sin(b-g)]).T/b[:,None]**2
 return F,J
def unpack(U):return U[:-1].reshape(-1,2),U[-1]/5
def pack(Y,g):return np.r_[Y.ravel(),5*g]
def mat(J):
 n=len(J);M=np.zeros((2*n,2*n+1));M[:,:-1]=-np.roll(np.eye(2*n),2,axis=1)
 for i,m in enumerate(J):M[2*i:2*i+2,2*i:2*i+2]+=m[:,:2]
 M[:,-1]=J[:,:,2].ravel()/5
 return M
def ev(U):
 Y,g=unpack(U);F,J=fast(Y,g)
 return err(Y,F),mat(J),*prod(J)
def unit(U):return U/np.linalg.norm(U)
def arc(U,d,h):
 V=U+h*d
 for i in range(9):
  f,M,t,p=ev(V)
  if norm(f)<3e-14:
   e=unit(np.linalg.solve(np.vstack((M,d)),np.r_[0*f,1]))
   if e@d<.97:break
   return V,e,t,p
  V-=np.linalg.solve(np.vstack((M,d)),np.r_[f,0])
 raise ValueError('arc')
def inside(Y,g):
 x,r=Y.T;z=((g/.018)**(1/3)-1.065)/.095
 t=x-(.2507425-.0006493*z-.0000267*z*z);v=t.clip(-.0045,.023)
 u=r-(.04024655-.0010749*z-.0000474*z*z)+v*np.polyval([.00352,-.00742,.01353,-.06766,.54747],z)-v*v*np.polyval([-.55,1.55,-3.45,10.45],z)/(1+v*(24-6.5*z+2.5*z*z))
 R=min(min(x)-.19,.32-max(x),min(r)-.016,.109-max(r))
 for i in np.where(r>=.05)[0]:
  for m in range(len(Y)):
   j=(i+1+m)%len(Y)
   if abs(u[j])>.00032:
    if (-1)**m*u[j]>0:return R,False
    break
   if not -.0045<t[j]<.023:return R,False
  else:return R,False
 return R,True
def seed(w):
 if w in data:return data[w][0]
 Y=[]
 for i in range(len(w)):
  def score(pair):
   v,j=pair
   return sum(2.**(-k)*(2*(v[(j+k)%8]==w[(i+k)%len(w)])+(v[(j-k)%8]==w[(i-k)%len(w)])) for k in range(8))
  v,j=max(((v,j) for v in data if len(v)==8 for j in range(8)),key=score)
  Y.append(data[v][0][j])
 return np.array(Y)
def tracepath(w):
 U=pack(seed(w),.028);d=np.zeros_like(U);d[-1]=-1
 for i in range(10):
  f,M,t,p=ev(U)
  if norm(f)<3e-14:break
  U[:-1]-=np.linalg.solve(M[:,:-1],f)
 Y,g=unpack(U);print(w,'start',norm(f),t,p,inside(Y,g),elapsed())
 assert norm(f)<1e-12 and t<-1-p and inside(Y,g)[1] and ''.join(str(int(r>.05)) for r in Y[:,1])==w
 d=unit(np.linalg.solve(np.vstack((M,d)),np.r_[0*f,1]))
 h=.0006;path=[U]
 for i in range(1200):
  try:V,e,l,b=arc(U,d,h)
  except ValueError:
   h/=2
   if h<1e-10:raise
   continue
  path.append(V)
  if l>=-1-b and t<-1-p:print('cross',i,U[-1]/5,V[-1]/5,t,l)
  if l>1+b or e[-1]>0 or norm(V[:-1][:len(w)]-V[:-1][len(w):])<.00015:
   print('end',i,V[-1]/5,l,b,e[-1],'half',norm(V[:-1][:len(w)]-V[:-1][len(w):]))
   return path
  U,d,t,p=V,e,l,b;h=min(.0006 if t<-100 else .00012,1.35*h)
 raise ValueError()
words=[]
for n in range(1,7):
 for a in itertools.product('01',repeat=n):
  v=''.join(a)
  if v.count('1')%2 and all(v<v[i:]+v[:i] for i in range(1,n)):words.append(''.join('0'+c for c in v))
paths={}
for w in words:
 try:paths[w]=tracepath(w)
 except Exception:
  import traceback
  traceback.print_exc()



assert len(paths)==13
def constraint(U,k):
 f,M,t,p=ev(U)
 return t-k*(1+p)
def correct(U,k,full=None):
 if full is None:f,M,t,p=ev(U)
 else:
  Y,g=unpack(U);F,J=full;f=err(Y,F);M=mat(J);t,p=prod(J)
 # null vector and particular solution via QR
 Q,R=np.linalg.qr(M.T,mode='complete');d=Q[:,-1]
 a=Q[:,:-1]@np.linalg.solve(R[:-1].T,f)
 def deriv(d):
  h=2e-8
  return (constraint(U+h*d,k)-constraint(U-h*d,k))/(2*h)
 m=deriv(d)
 if norm(a)>1e-15:c=deriv(unit(a))*np.linalg.norm(a)
 else:c=0
 return U-a-d*((t-k*(1+p)-c)/m)
def guess(U,k):
 for i in range(12):
  V=correct(U,k)
  if norm(U-V)<2e-14:return V
  U=V
 raise ValueError('guess')
def batch(dic,dt):
 X=np.vstack([inp(*unpack(U)) for U in dic.values()])
 F,J=exact(X,dt);out={}
 for name,U in dic.items():
  q=len(U)//2;out[name]=F[:q],J[:q];F,J=F[q:],J[q:]
 return out
def refine(dic,dt):
 for i in range(3):
  blocks=batch(dic,dt);new={}
  for name,U in dic.items():
   F,J=blocks[name];k=name[1]
   if k==2:
    Y,g=unpack(U);V=U.copy();V[:-1]-=np.linalg.solve(mat(J)[:,:-1],err(Y,F))
   else:V=correct(U,k,(F,J))
   new[name]=V
  dic=new
 return dic,batch(dic,dt)
starts,blocks=refine({(w,2):path[0] for w,path in paths.items()},.08)
guesses={};pd=set()
for w,path in paths.items():
 Y,g=unpack(starts[w,2]);F,J=blocks[w,2]
 print('seed',w,'res tr det R W',norm(err(Y,F)),*prod(J),*inside(Y,g),'nodes',len(path))
 assert inside(Y,g)[1] and prod(J)[0]<-1-prod(J)[1] and norm(err(Y,F))<1e-12
 q=len(w);U=path[-1]
 if norm(U[:q]-U[q:-1])<.0003:
  pd.add(w);guesses[w,1]=guess(np.r_[(U[:q]+U[q:-1])/2,U[-1]],-1)
 for k in [-1,0,1]:
  if k==1 and w in pd:continue
  U=min(path[-200:],key=lambda V:abs(constraint(V,k)))
  guesses[w,k]=guess(U,k)
 for k in (-1,0,1):print('approx',w,k,guesses[w,k][-1]/5)
for w,g in [('01',.017234),('0001',.018012)]:
 U=min(paths[w],key=lambda U:abs(U[-1]/5-g)).copy();U[-1]=5*g
 for i in range(5):
  f,M,*_=ev(U);U[:-1]-=np.linalg.solve(M[:,:-1],f)
 guesses[w,2]=U
# For a doubling the reduced cycle must have multiplier -1.
def rename(key):
 w,k=key
 return (w+'P',-1) if k==1 and w in pd else key
def run(keys,dt):
 dic,blocks=refine({rename(key):guesses[key] for key in keys},dt)
 return {key:dic[rename(key)] for key in keys},{key:blocks[rename(key)] for key in keys}
sol,B=run(guesses,.08)
for name,U in sol.items():
 Y,g=unpack(U);F,J=B[name];t,p=prod(J)
 print('direct',*name,g,'res tr det',norm(err(Y,F)),t,p)
 if name[1]==2:print('literature',g,np.roots([1,-t,p]))
def width(w):return (sol[w,-1][-1]-sol[w,1][-1])/5
top=sorted(paths,key=width,reverse=True)[:5]
keys=[(w,k) for w in top for k in (1,-1)]
base,_=run(keys,-2e-13)
again,_=run(keys,-1e-13)
print('adaptive rtol 2e-13 to 1e-13 atol=rtol/10')
for w in top:print('adaptive base a b',w,*[base[w,k][-1]/5 for k in (1,-1)])
for w in top:print('halfTol delta a b',w,*[(again[w,k][-1]-base[w,k][-1])/5 for k in (1,-1)])
# Real five-point stencil on each step
X=np.vstack([inp(*unpack(sol[w,0])) for w in paths])
h=2e-6
A=direct(np.vstack([X+c*h*d for c in (-2,-1,1,2) for d in np.eye(3)[:2]]),.073).reshape(4,2,len(X),2)
FD=((A[0]-8*A[1]+8*A[2]-A[3])/(12*h)).transpose(1,2,0)
def product(J):
 M=np.eye(2)
 for A in J:M=A[:,:2]@M
 return M
rows=[]
for w,path in paths.items():
 q=len(w);U=sol[w,0];Y,g=unpack(U);F,J=B[w,0]
 M=product(J);L=product(FD[:q]);de=norm(FD[:q]-J[:,:,:2]);FD=FD[q:]
 print('jac',w,'maxStep maxReturn relative',de,norm(M-L),norm(M-L)/norm(M),'complex',M,'fd',L)
 print('g0 orbit',w,Y)
 a=sol[w,1][-1]/5;b=sol[w,-1][-1]/5
 A=guesses[w,1];Z=guesses[w,-1]
 if w in pd:A=np.r_[A[:-1],A]
 d=unit(Z-A);samples=[]
 for frac in np.linspace(0,1,101):
  V=A+(Z-A)*frac
  for i in range(8):
   f,m,t,p=ev(V)
   if norm(f)<1e-13:break
   V-=np.linalg.solve(np.vstack((m,d)),np.r_[f,0])
  assert norm(f)<1e-12
  samples.append((*inside(*unpack(V)),V[-1]/5,t/(1+p)))
 if w not in pd:
  Q=np.linalg.qr(ev(A)[1].T,mode='complete')[0][:,-1]
  print('fold slope rises both sides',w,*[(arc(A,Q,h0)[0][-1]-A[-1])/5 for h0 in (-1e-5,1e-5)])
 R,W,G,T=np.array(samples).T
 print('segment',w,'Rmin Wpass nJ maxNegativeDeltaGamma maxDeltaNormalizedTrace',min(R),sum(W),sum(G>=.0165),max(np.diff(G)*-1),max(np.diff(T)))
 assert a<g<b and min(np.diff(G))>0 and max(np.diff(T))<0
 sep=min(norm(Y-np.roll(Y,j,axis=0)) for j in range(1,q))
 print('period separation',w,sep)
 rows.append(dict(q=q,word=w,a=a,b=b,width=b-a,g0=g,x=Y[0,0],r=Y[0,1],parent=q//2 if w in pd else 'fold',Rmin=min(R),Wpass=int(sum(W)),nJ=int(sum(G>=.0165)),tr=prod(J)[0],det=prod(J)[1],stepDiff=de,returnDiff=norm(M-L),returnRel=norm(M-L)/norm(M)))
with open('windows.csv','w',newline='') as file:
 writer=csv.DictWriter(file,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
print('counts',[(q,sum(len(w)==q for w in paths)) for q in range(2,13,2)])
print('count above .019',sum(row['g0']>.019 for row in rows))

