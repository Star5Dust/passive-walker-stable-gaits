from run import *
import pw_rig as pw
from flint import arb as A,ctx
pw.N=12;ctx.prec=88
def ball(x,r,g0,e,eg,full=False):
 g=A(str(g0),eg);X=A(str(x),e);r=A(str(r),e)
 s=(g/A('.018')).root(3);a=X*s;w=-(2*(r*a*a+1-(a-g).cos())).sqrt()
 y=pw.init_state(a,w,False)
 for da,dr,dg in [(s,0,0),(0,1,0),(a/(3*g),0,1)]:
  dw=(2*r*a*da+a*a*dr+(a-g).sin()*(da-dg))/w
  y.extend([da,dw,2*da,2*(2*a).sin()*w*da+(1-(2*a).cos())*dw])
 # fixed dyadic time steps. track three monotone crossings
 phase=0;h=A(1)/8
 for j in range(42):
  y,S=pw.integrate(y,g,h,True,True,h)
  step=S[0]
  def at(t):return [step.value(i,t) for i in range(16)]
  def H(z):return z[2]-2*z[0]
  def V(z):return z[3]-2*z[1]
  for k in range(8):
   l=k*h/8;u=l+h/8;z=at(l.union(u))
   if phase==0:
    if V(z)>0:
     if H(at(u))>0:phase=1
     continue
    return 'start'
   if phase==1:
    if H(z)>0:continue
    if not V(z)<0:return 'down'
    if H(at(u))<0:phase=2
    continue
   if V(z)<0 or H(z)<0:continue
   if not V(z)>0:return 'up'
   # begin bracket, permit spanning steps
   L=j*h+l;W=None
   for jj in range(5):
    for kk in range(k if jj==0 else 0,8):
     t=kk*h/8;U=t+h/8;Z=at(t.union(U))
     if not V(Z)>0:return 'wide'
     if H(Z).contains(0):
      Rng=t.union(U)
      for _ in range(4):
       mid=Rng.mid()
       try:Rng=Rng.intersection(mid-H(at(mid))/V(at(Rng)))
       except ValueError:break
      else:
       Z=at(Rng)
       if W is None:W=Z
       else:W=[p.union(q) for p,q in zip(W,Z)]
     if H(at(U))>0:
      b=-W[0];v=W[1];c=(2*b).cos();E=r*a*a+1-(b+g).cos();R=(c*c*E+(b-g).cos()-1)/b**2
      J=[]
      for i in range(4,16,4):
       dg=int(i==12);dt=-H(W[i:i+4])/V(W);db=-W[i]-v*dt;dv=W[i+1]+(-b-g).sin()*dt
       J.extend([(db-b*dg/(3*g))/s,(c*c*(int(i==8)*a*a+2*r*a*[s,0,a/(3*g)][i//4-1]+(b+g).sin()*(db+dg))-4*c*(2*b).sin()*E*db-(b-g).sin()*(db-dg)-2*b*R*db)/b**2])
      if full:return [b/s,R],np.array(J[:4],object).reshape(2,2).T
      return [float((h*(j+jj)+U-L)),float(V(W).lower()),*[float(q.rad()) for q in J]]
    y,S=pw.integrate(y,g,h,True,True,h);step=S[0]
   return 'span'
 return 'time'
if __name__=="__main__":
 for p in [(.25324,.04431,.004),(.24563,.09703,.004),(.195,.108,.006),(.25,.04,.016),(.31,.02,.024),(.242,.104,.024)]:
  for e in [1e-4,1e-5,5e-6,1e-6,1e-7]:
   t=time.perf_counter();print(*p,e,ball(*p,e,e/10),time.perf_counter()-t)
 print('seconds',time.perf_counter()-start)


