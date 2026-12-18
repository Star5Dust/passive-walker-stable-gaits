from d4 import *
def poly(v,z):
 y=const(0.)
 for a in v[::-1]:
  k=const(a);k[-1]=1e-14
  y=add(mul(y,z),k)
 return y
def curve(t,f,g,kappa):
 return add(solve(mul(g,mul(t,t)),add(const(1.),mul(t,kappa))),mul(f,t),-1.)
def flow(c,w):
 t,u,s=box(c,w);z=scale(add(s,const(-1.065)),1/.095);z[-1]+=1e-13
 a,h,f,g,kappa=[poly(v,z) for v in coef]
 x=add(a,t);r=add(add(h,u),curve(t,f,g,kappa))
 _,X,R,*info=model(x,r,s)
 T=add(X,a,-1.);U=add(add(R,h,-1.),curve(T,f,g,kappa),-1.)
 if not (np.isfinite([T,U]).all() and max(norm(T),norm(U))<1):raise ArithmeticError()
 return np.array([T,U])
def test(ns,nt,local=False):
 start=time.time();rows=[]
 for j in range(ns):
  s=.97+.19*(j+.5)/ns
  for i in range(nt):
   l,h=(-.0016,.0016) if local else (-.0045,.023)
   c=np.array([l+(h-l)*(i+.5)/nt,0.,s]);w=np.array([(h-l)/2/nt,eps,.095/ns])
   W=w*1.4
   P=flow(c,W)
   B=boxeval(P,c,w,c,W)
   if not np.isfinite(B).all():raise ArithmeticError()
   v,e=B[0,0]
   if local:
    (a,b),(d0,d1)=B[0,1:];(f,g),(u,m0)=B[1,1:]
    # cone |t|<=5|u|
    D=arb(a,b)*arb(u,m0)-arb(f,g)*arb(d0,d1)
    out=[.0016-abs(v)-e,1-abs(a)-b-(abs(d0)+d1)/5,-u-m0-5*(abs(f)+g)-1,float(D.lower()),1-float(D.upper())]
   else:
    out=[v-e+.0045,.023-v-e,max(.0016-abs(v)-e,abs(c[0])-w[0]-abs(v)-e)]
    for sign in [-1,1]:
     y=c.copy();y[1]=sign*eps;ww=w.copy();ww[1]=0.
     k,r=boxeval(P,y,ww,c,W)[1,0]
     out.append(-sign*k-r-eps)
   if not np.isfinite(out).all():raise ArithmeticError()
   rows.append([*out,i,j])
 R=np.array(rows)
 for k in range(len(out)):print(k,R[R[:,k].argmin()])
 print('local',local,'time',time.time()-start)
 return R[:,:-2].min()
def inside():
 # N in int R and r(L)<.043, by interval evaluation over |z|<=1
 a,h,f,g,kappa=[arb(v[0],sum(map(abs,v[1:]))+1e-12) for v in coef]
 out=[]
 for lo_,hi_,n in [(-.0045,.023,64),(-.0016,.0016,16)]:
  X=[];Y=[]
  for i in range(n):
   l=lo_+(hi_-lo_)*i/n;k=lo_+(hi_-lo_)*(i+1)/n;t_=arb((l+k)/2,(k-l)/2+1e-12)
   x=a+t_;r=h+arb(0,eps)-f*t_+g*t_*t_/(1+kappa*t_)
   X+=[float(x.lower()),float(x.upper())];Y+=[float(r.lower()),float(r.upper())]
  if not np.isfinite([X,Y]).all():raise ArithmeticError()
  out.append((min(X),max(X),min(Y),max(Y)))
 print('N box',out[0],'L box',out[1])
 if not (.19<out[0][0] and out[0][1]<.32 and .016<out[0][2] and out[0][3]<.109 and out[1][3]<.045):raise ArithmeticError('containment')
if __name__=='__main__':
 inside()
 v=test(8,16,True);u=test(8,24)
 if not min(v,u)>1e-8:raise ArithmeticError()
