"""Prefix bounds at gamma = 0.028: separate recomputation (does not use check.py, link.npz, ext_c2.npz or the cell graph).

Run from the distribution root:   python -B checks/prefix/recompute.py [--negative]
Only stored input: checks/reimpl_horseshoe/logs/map.npy.  Nothing is written.  --negative: seam 0.04, must fail.
"""
import time, sys, os
start=time.perf_counter(); import atexit; atexit.register(lambda:print("seconds",time.perf_counter()-start))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from fractions import Fraction as Q
from math import factorial
from pathlib import Path
np.seterr(all='raise',under='ignore')
def require(ok,msg):
    if not np.all(ok): raise ArithmeticError(msg)
def down(x):return np.nextafter(x,-np.inf)
def up(x):return np.nextafter(x,np.inf)
class B:
    __array_priority__=100
    def __init__(self,l,h=None):
        self.l=l
        self.h=l if h is None else h
    def __getitem__(self,i):return B(self.l[i],self.h[i])
    def __neg__(self):return B(-self.h,-self.l)
    def __add__(self,y):
        y=box(y)
        return B(down(self.l+y.l),up(self.h+y.h))
    __radd__=__add__
    def __sub__(self,y):return self+-box(y)
    def __rsub__(self,y):return -self+y
    def __mul__(self,y):
        y=box(y)
        a,b,c,d=self.l*y.l,self.h*y.l,self.l*y.h,self.h*y.h
        return B(down(np.minimum(np.minimum(a,b),np.minimum(c,d))),up(np.maximum(np.maximum(a,b),np.maximum(c,d))))
    __rmul__=__mul__
    def __truediv__(self,y):
        y=box(y)
        require(y.l>0,'divisor')
        return self*B(down(1/y.h),up(1/y.l))
    def __repr__(self):return f'[{np.min(self.l):.17g},{np.max(self.h):.17g}]'
def box(x):return x if isinstance(x,B) else B(x)
def dec(t):
    q=Q(t); f=float(q)
    require(Q(down(f))<q<Q(up(f)),'decimal')
    return B(down(f),up(f))
def sine(x):
    require((x.l>=0)&(x.h<1),'sin domain')
    z=x*x
    p=B(0)
    for k in range(8,-1,-1):p=p*z+dec(Q((-1)**k,factorial(2*k+1)))
    return x*p+B(-1e-16,1e-16)
g=dec('.028')
s=B(1.158,1.160)
# exact bisection on dyadic rationals
a,b=Q(s.l),Q(s.h)
for _ in range(55):
    m=(a+b)/2
    if 18*m**3<28:a=m
    else:b=m
s=B(down(float(a)),up(float(b)))
require(18*Q(s.l)**3<28<18*Q(s.h)**3,'root')
h=(s-dec('1.065'))/dec('.095')
def poly(t):
    p=B(0)
    for q in reversed(t.split()):p=p*h+dec(q)
    return p
X=poly('.2507425 -.0006493 -.0000267')
R=poly('.04024655 -.0010749 -.0000474')
F=poly('.54747 -.06766 .01353 -.00742 .00352')
G=poly('10.45 -3.45 1.55 -.55')
K=poly('24 -6.5 2.5')
L,U,e,d,T=map(dec,['-.0045','.023','.00032','.0016','.05'])
print('gamma=.028 rule b R=[.19,.32]x[.016,.109] s',s,'hat',h,'chart',X,R,F,G,K)
print('I=[-.0045,.023] e=.00032 d=.0016 r*=.05')
def find_root():
    # distribution root = the folder that contains checks/reimpl_horseshoe; in the code archive it is two levels above this folder
    for a in Path(__file__).resolve().parents[1:]:
        for c in (a,a/'code'):
            if (c/'checks/reimpl_horseshoe/logs/map.npy').is_file():return c
    raise ArithmeticError('distribution root not found')
data=np.load(find_root()/'checks/reimpl_horseshoe/logs/map.npy',allow_pickle=False)
require(data.shape==(3432,23) and np.isfinite(data).all() and (data[:,2:7]>0).all() and (data[:,-1]>=0).all(),'archive')
print('models',len(data),'min slope/node/phase',data[:,4:7].min(0),'max remainder',data[:,-1].max())
def coord(i,n,o,w):
    return (B(i,i+1)*w+B(o*n))/ (10000*n)
def images(i,j,n):
    x=coord(i,n,1900,30); r=coord(j,n,160,12)
    p=data[(i//n)*78+j//n]
    a=(x-p[:,0])/(2*p[:,2]);b=(r-p[:,1])/(2*p[:,3])
    for z in (a,b):require((z.l>=-.5)&(z.h<=.5),'model domain')
    y=B(-p[:,-1],p[:,-1])
    k=7
    A=[B(1)];D=[B(1)]
    for l in range(5):
        for m in range(l+1):
            y=y+A[m]*D[l-m]*p[:,k];k+=1
        A.append(A[-1]*a);D.append(D[-1]*b)
    ok=(y.l<=dec('.32').h)&(y.h>=dec('.19').l)
    y=B(np.maximum(y.l[ok],dec('.19').l),np.minimum(y.h[ok],dec('.32').h))
    t=s*x[ok]; c=s*y
    E=t*t*r[ok];z=sine(2*c);v=sine((c+g)/2)
    q=(E+2*sine(c)*sine(g)-z*z*(E+2*v*v))/(c*c)
    return np.flatnonzero(ok),y,q,x,r
def grid(z,n,o,w):
    q=(z*10000-o)*n/w
    return np.floor(q.l).astype(int),np.floor(q.h).astype(int)
def graph():
    i,j=np.indices((44,78)).reshape(2,-1)
    for n in (1,2,4,8,16,32,64,128):
        f,y,q,x,r=images(i,j,n)
        a,b=grid(y,n,1900,30);c,d=grid(q,n,160,12)
        c=np.maximum(c,0);d=np.minimum(d,78*n-1)
        key=i*78*n+j;order=key.argsort();key=key[order]
        src=[];dst=[]
        for t in range(max(b-a)+1):
            k=np.flatnonzero((a+t<=b)&(c<=d))
            base=(a[k]+t)*78*n
            lo=key.searchsorted(base+c[k]);hi=key.searchsorted(base+d[k]+1)
            cnt=hi-lo
            src.append(np.repeat(f[k],cnt))
            dst.append(order[np.repeat(lo-cnt.cumsum()+cnt,cnt)+np.arange(cnt.sum())])
        u=np.concatenate(src);v=np.concatenate(dst)
        while True:
            mask=(np.bincount(u,minlength=len(i))>0)&(np.bincount(v,minlength=len(i))>0)
            keep=mask[u]&mask[v]
            if keep.all():break
            u=u[keep];v=v[keep]
        i=i[mask];j=j[mask]
        print('n cells edges',n,len(i),len(u),flush=True)
        require(len(i)>0,'empty')
        if n==128:
            idx=mask.cumsum()-1
            return x[mask],r[mask],idx[u],idx[v]
        i=np.repeat(i*2,4)+np.tile([0,0,1,1],len(i))
        j=np.repeat(j*2,4)+np.tile([0,1,0,1],len(j))
x,r,src,dst=graph()
theta=s*x
w=sine((theta-g)/2)
rad=2*(r*theta*theta+2*w*w)
z=theta-B(down(np.sqrt(rad.l)),up(np.sqrt(rad.h)))
print('x r z',x,r,z)
def inside(cx,cy,a,b,c,d,l,h,p,q):
    det=b*B(c)-a*B(d)
    A=((z-cy)*c-(theta-cx)*d)/det
    D=((theta-cx)*b-(z-cy)*a)/det
    return (A.l>l)&(A.h<h)&(D.l>p)&(D.h<q)
zero=inside(.2986058636430264,.018155820719431656,.8032332112389055,.5956646777867862,.9996185151439972,.027619271918539322,-.006387378149775346,.0039046812248615674,-.010530771260499092,.012420042997954886)
one=inside(.27091280277371477,.00272020919910463,.9246752946117488,.38075661456457394,.9765760650535046,-.21517246376944538,-.007638428464596199,.010366936404404004,-.009506694616537094,.015060901423228459)
print('membership',zero.sum(),one.sum(),'unresolved',sum(~(zero^one)))
require(zero^one,'membership')
t=x-X
v=B(np.clip(t.l,L.l,U.l),np.clip(t.h,L.h,U.h))
u=r-R+F*v-G*v*v/(1+K*v)
def pre(mask):return zero & (np.bincount(src[mask[dst]],minlength=len(zero))>0)
def check(name,mask,value,relation,bound,threshold):
    require(mask.any(),'empty prefix')
    y=value[mask]
    bnd=dec(bound)
    if relation=='<':
        ok=y.h<bnd.l
        margin=threshold-bnd
    else:
        ok=y.l>bnd.h
        margin=bnd-threshold
    # Print a strict lower bound in millionths, rounded down.
    units=int(np.floor(down(margin.l*1000000)))
    print(name,mask.sum(),y,relation,bound,'margin >',format(Q(units,1000000),'.6f'),flush=True)
    require(ok & (units>0),name+' failed')
print('grid 44x78 steps .003 .0012; Taylor degree 4, sin degree 17 tail 1e-16')
print('supplement C2 C3 eps_i -1 +1 (imported)')
if sys.argv[1:]==['--negative']:
    print('NEGATIVE CONTROL r*=.04')
    T=dec('.04')
else:require(not sys.argv[1:],'usage: recompute.py [--negative]')
check('0 r',zero,r,'<','.044529',T)
check('1 r',one,r,'>','.070843',T)
check('0 t',zero,t,'>','-.003475',L)
check('0 t',zero,t,'<','.019237',U)
m=one
for k,bnd in enumerate(['.029318','-.004442','.001322','-.000428','.000085']):
    check('0'*k+'1 u',m,u,'<' if k%2 else '>',bnd, B(0) if k==4 else (-e if k%2 else e))
    m=pre(m)
m=zero
for _ in range(4):m=pre(m)
check('00000 u',m,u,'>','-.000184',-e)
check('00000 u',m,u,'<','.000108',e)
print('PASS')
