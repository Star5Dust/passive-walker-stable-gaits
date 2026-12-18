from tm import *
from fractions import Fraction as F
assert d==4 and dim==3
@njit
def convert(p,u):
 # v=(s-c)/a, q=(gamma-.018*c^3)/(.018*c^3)
 x,r,t=const(0.),const(0.),const(0.)
 x[3]=1.;r[2]=1.;t[1]=1.
 x=finish(x,0.);r=finish(r,0.);t=finish(t,0.)
 q=add(const(u**2*3),t,3*u+u**3)
 q[-1]+=1.e-15
 v=const(0.)
 for j in range(5):
  h=scale(v,u)
  v=add(v,add(q,mul(h,add(const(3.),mul(h,add(const(3.),h)))),-1.),1/(3*u));v[-1]=0.
 hu=const(u);hu[-1]+=1.e-16
 h=mul(hu,v)
 res=norm(add(q,mul(h,add(const(3.),mul(h,add(const(3.),h)))),-1.))
 assert norm(h)<.09 and u>.01 and u<.06
 v[-1]=res/(2.4*u)*1.001
 out=const(0.)
 for j in range(m):
  y=const(p[j])
  for i in range(ex[j,0]):y=mul(y,x)
  for i in range(ex[j,1]):y=mul(y,r)
  for i in range(ex[j,2]):y=mul(y,v)
  out=add(out,y)
 assert math.isfinite(p[-1]) and p[-1]>=0
 out[-1]+=p[-1]*1.00001
 return out
t=time.perf_counter()
data=np.load('logs/c2.npz')
assert np.array_equal(ex[1:4],np.eye(3,dtype=int)[::-1])
B=[]
for key,p in zip(data['keys'],data['p']):
 i,j,k,nx,nr,ns=map(int,key)
 a=F(51,200*ns);c=F(3,5)+(2*k+1)*a
 B.append(convert(p[0],float(a/c)))
B=np.array(B)
assert np.isfinite(B).all()
np.savez('logs/gamma.npz',keys=data['keys'],ex=ex,coef=B[:,:m],err=B[:,-1])
print('max gamma remainder',B[:,-1].max(),'time',time.perf_counter()-t)

