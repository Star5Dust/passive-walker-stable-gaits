import time
start=time.perf_counter()
from boxes import *
from flint import arb as A,ctx
ctx.prec=90
g0=A('0.028')+A(0,'1e-16')
S=(g0*1000/18).root(3)
def H0(x,U):
 z=S*x
 return U+1000/S**2*(2*z.sin()*g0.sin()-(2*z).sin()**2*(U*S**2/1000+1-(z+g0).cos()))
def D(x,U):
 z=S*x
 return 1000/S*(2*z.cos()*g0.sin()-2*(4*z).sin()*(U*S**2/1000+1-(z+g0).cos())-(2*z).sin()**2*(z+g0).sin())
def C(x):return (2*S*x).cos()**2
def check(t,*msg):
 if not t:raise ArithmeticError(msg)
def interval(l,h):return A(float(l)).union(A(float(h)))
def xi(U,V):
 z=float(inv(float(U),float(V)))
 a=A(z)-A('1e-10');b=A(z)+A('1e-10')
 check(.19<a and b<.32 and H0(a,U)>V and H0(b,U)<V,'inverse',U,V)
 return a.union(b)
def pieces(x,r):
 for ii in range(max(0,int((float(x.lower())-.19)/.003)-1),min(44,int((float(x.upper())-.19)/.003)+2)):
  for jj in range(max(0,int((float(r.lower())-.016)/.0012)-1),min(78,int((float(r.upper())-.016)/.0012)+2)):
   t=data[ii*78+jj]
   X=A(t[0],t[2]);R=A(t[1],t[3])
   if not X.overlaps(x) or not R.overlaps(r):continue
   yield t,X.intersection(x),R.intersection(r)
def Y(t,x,r):
 a=(x-A(t[0]))/(2*A(t[2]));b=(r-A(t[1]))/(2*A(t[3]))
 check(abs(a)<.501 and abs(b)<.501,'domain')
 z=A(0,t[-1]);d=e=A(0,t[-1]*2.01)
 aa=[A(1),a,a*a,a*a*a,a*a*a*a];bb=[A(1),b,b*b,b*b*b,b*b*b*b]
 for (l,m),c in zip(ij,t[7:-1]):
  z+=A(c)*aa[l]*bb[m]
  if l:d+=A(c)*l*aa[l-1]*bb[m]
  if m:e+=A(c)*m*aa[l]*bb[m-1]
 return z,d/(2*A(t[2])),e/(2*A(t[3]))
def point(u,v):
 x=xi(u,v);r=v/(1000*x*x)
 for t,a,b in pieces(x,r):
  if A(t[0],t[2]).contains(x) and A(t[1],t[3]).contains(r):return H0(Y(t,x,r)[0],v)
 raise ArithmeticError('point')
def scan(x,r,U,bit,depth=0):
 global count
 for t,a,b in pieces(x,r):
  def test(a,b,k):
   global count
   y,d,e=Y(t,a,b);K=d-2*b/a*e
   if U is None:
    val=[K]
   else:
    check(y>.19 and y<.32,"image",y)
    h=D(y,1000*a*a*b);l=D(a,U)
    B=-h*K*C(a)/l
    J=C(y)+h*(e/(1000*a*a)+K/l)
    det=K*C(y)*(a/y)**2
    val=[K,-B,(2*bit-1)*J+B-1,det,-h,-l,2+B]
   if all(z>0 for z in val):
    count+=1
    for j,z in enumerate(val):mins[j]=min(mins[j],float(z.lower()))
    return
   if k>=12:raise ArithmeticError((a,b,U,bit,val))
   if float(a.rad())>2*float(b.rad()):
    for z in (a.lower(),a.upper()):test(z.union(a.mid()),b,k+1)
   else:
    for z in (b.lower(),b.upper()):test(a,z.union(b.mid()),k+1)
  test(a,b,depth)
check(valid_map(data),"map widths or remainders")
check(n==128 and all(np.isfinite(a).all() for a in (i,j,x,r,u,v)),"graph")
mins=[1000.]*7;count=0
for k in range(131):
 a=A(.190+k*.001,.00051)
 check(D(a,A(6,6))< -10,'monotone',a,D(a,A(6,6)))
for ii in range(44):
 for jj in range(78):
  t=data[ii*78+jj]
  for h,base,step,idx in [(0,190,3,ii),(1,16,1.2,jj)]:
   l=A(base)/1000+A(str(step))*idx/1000
   check(abs(A(t[h])-(l+A(str(step))/2000))<A('1e-14') and A(t[h+2])>A(str(step))/2000+A('1e-13'),'tile')

check(min(abs(r-.06))>.001,'labels')
vals,_,_=boxes(3,3)
wide=ranges(3,3)+np.array([[-.0015],[.0015]])
wide[0]=np.minimum(wide[0],vals[0]);wide[1]=np.maximum(wide[1],vals[1])
margin=100.;ext=[[],[]]
for w in range(128):
 bit=(w>>3)&1
 def limits(y):
  return min(y[0,w//2],y[0,w//2+64]),max(y[1,w//2],y[1,w//2+64])
 lo,hi=limits(wide);l,h=wide[:,w]
 check(0<lo<hi<12 and 0<l<=vals[0,w]<vals[1,w]<=h<12 and (l>3.8 if bit else h<2.8),"energy",w)
 a=xi(A(lo),A(h)).union(xi(A(hi),A(l)))
 b=interval(l,h)/(1000*a*a)
 check(a>.19 and a<.32 and b>.016 and b<.109 and (b>.06 if bit else b<.06),'R',w,a,b)
 ext[bit].append([float(a.lower()),float(a.upper()),float(b.lower()),float(b.upper())])
 scan(a,b,interval(lo,hi),bit)
 for d in (0,1):
  side=d^bit^1
  V=A(vals[d,w]);U=A(limits(vals)[side])
  F=point(U,V)
  for t in (0,1):
   gap=(F-A(vals[side,(2*w+t)%128]))*(2*side-1)
   check(gap>0,'cover',w,d,t,gap)
   margin=min(margin,float(gap.lower()))
print('dominance',count,mins,'cover',margin)
for bit in (0,1):
 e=np.array(ext[bit])
 print(bit,e.min(0),e.max(0))
 scan(interval(e[:,0].min()-1e-8,e[:,1].max()+1e-8),interval(e[:,2].min()-1e-8,e[:,3].max()+1e-8),None,bit)
print('injectivity',count,mins[0],time.perf_counter()-start)


