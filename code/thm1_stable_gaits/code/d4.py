from grid import *
coef=[[.2507425,-.0006493,-.0000267],[.04024655,-.0010749,-.0000474],[.54747,-.06766,.01353,-.00742,.00352],[10.45,-3.45,1.55,-.55],[24.,-6.5,2.5]]
def chart(s):
 return [np.polynomial.polynomial.polyval((s-1.065)/.095,v) for v in coef]
eps=.00032
def cut(I,B,n,s,ds):
 x,r=(lo[:2]+(I+.5)*wid[:2]/n).T
 y,b=B[:,:,0,0].T;dy,db=B[:,:,0,1].T
 a,h,f,g,kappa=chart(s);t=y-a;dt=dy+.008*ds+1e-10
 if not np.all((y-dy>.1)&(y+dy<.4)):raise ArithmeticError()
 # clamp t for the globally defined test
 T=np.clip(t,-.0045,.023)
 u=b-h+f*T-g*T*T/(1+kappa*T)
 du=db+.013*ds+.9*dt+(1.4*abs(T)+200*T*T)*ds+1e-9
 dr=.0465/n+1e-10
 if not np.isfinite([t,dt,u,du,u-du,eps+du]).all():raise ArithmeticError()
 near=(r+dr>=.05)&(abs(u)<=eps+du)
 def mn(v):return np.min(v,initial=1.)
 counts=[int(near.sum()),int((abs(r-.05)<=dr).sum())]
 margins=[mn(t[near]-dt[near]+.0045),mn(.023-t[near]-dt[near]),mn((-eps-u-du)[abs(r-.05)<=dr])]
 if not np.isfinite(margins).all():raise ArithmeticError()
 return (r-dr<.05)|(u-du<eps),margins,counts
def verify(l,N,data,lev):
 n=2**lev;s=.97+.19*(l+.5)/N;ds=.095/N
 I,B,L,U=refine(data,l,N,lev)
 M=min(I.min(),n-1-I.max())
 h,V,cnt=cut(I,B,n,s,ds)
 I,B,L,U=I[h],B[h],L[h],U[h]
 keep=cyc(n,I,L,U)
 I,B=I[keep],B[keep]
 v=2*(s-ds)*(B[:,0,0,0]-B[:,0,0,1])
 assert np.all((0<v)&(v<1))
 assert np.all(abs(v**3-v*v*v)<1e-14)
 D=det(I,B,n)*(1-(v-v**3/6)**2)+1e-7
 if not np.isfinite(D).all():raise ArithmeticError()
 return [l,len(I),M,*V,D.max(),*I[D.argmax()],*cnt]
if __name__=='__main__':
 t=time.time();data=load();N=int(sys.argv[1]);lev=int(sys.argv[2])
 rows=[]
 for l in range(N):
  row=verify(l,N,data,lev);rows.append(row);print(*row,flush=True)
 a=np.array(rows)
 if len(rows)!=64 or N!=64 or lev!=9:raise ArithmeticError('parameters')
 print('slices with entry cells / seam cells (0 = vacuous)',(a[:,9]>0).sum(),(a[:,10]>0).sum())
 print('min',a.min(0),'maxdet',rows[a[:,6].argmax()],'wall',time.time()-t)
 if not (a[:,2:6].min()>0 and a[:,6].max()<.685):raise ArithmeticError('incomplete')

