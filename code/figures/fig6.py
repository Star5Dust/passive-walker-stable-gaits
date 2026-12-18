from style import *
mpl.rcParams.update({'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9}) # about 8 pt at the printed width
from scipy.optimize import newton
F=folds()
g0=F[0]['gamma'];x0,y0=F[0]['center']
X=np.load(P/'thm4_tangencies/snapshot/snapshot/logs/fold1.npz')['x']
@njit(cache=True)
def iterate(x,v,g,n):
 for i in range(n):x,v=step(x,v,g,.003)
 return np.array([x,v])
def curves(g):
 p=np.array(state(*fixed(g),g))
 p=solve(lambda z:iterate(*z,g,1)-z,p,tol=1e-12).x
 B=np.array([(iterate(*(p+e),g,1)-iterate(*(p-e),g,1))/2e-7 for e in np.eye(2)*1e-7]).T
 w,V=np.linalg.eig(B);u=V[:,w.argmin()];u=u/u[0];l=np.linalg.inv(V)[w.argmin()]
 def unstable(s):return iterate(*(p+s*u),g,15)
 def stable(x,v):return l@(iterate(x,v,g,10)-p)
 s=X[24,0]-X[0,0]
 s=newton(lambda r:unstable(r)[0]-x0,s,x1=s*1.001,tol=1e-14)
 v=newton(lambda r:stable(x0,r),y0,x1=y0+1e-8,tol=1e-13)
 U=[];S=[]
 for sign in [-1,1]:
  vv=v;ss=s
  for x in x0+sign*np.linspace(0,.00016,41):
   vv=newton(lambda r:stable(x,r),vv,x1=vv+1e-8,tol=1e-13)
   ss=newton(lambda r:unstable(r)[0]-x,ss,x1=ss*1.00001,tol=1e-14)
   a,b=unstable(ss)
   assert abs(a-x)<1e-9
   U.append(b);S.append(vv)
 return [np.r_[z[40:0:-1],z[41:]] for z in [U,S]]
delta=1e-6
G=g0+np.arange(-1,2)*delta
C=[curves(g) for g in G]
diff=np.array([u-s for u,s in C])
print(diff[:,[0,40,-1]])
assert abs(diff[1,40])<1e-9 and diff[0].min()>0 and diff[2,40]<0 and min(diff[2,[0,-1]])>0
dx=np.linspace(-.00016,.00016,81)
m=(C[1][1][41]-C[1][1][39])/(dx[41]-dx[39])
f,axes=plt.subplots(1,3,figsize=(5,2.38),sharey=True)
f.subplots_adjust(left=.125,right=.975,bottom=.39,top=.81,wspace=.16)
for j,(ax,(u,s)) in enumerate(zip(axes,C)):
 for y,col,ls in [(u,blue,'--'),(s,red,':')]:
  ax.plot(dx*1e4,(y-y0-m*dx)*1e6,color=col,ls=ls,lw=1.35)
 ax.text(.5,1.1,[r'$\gamma_* - 10^{-6}$',r'$\gamma_*$',r'$\gamma_* + 10^{-6}$'][j],transform=ax.transAxes,ha='center')
 ax.set_xticks([-1,0,1])
axes[1].plot(0,0,'ko',ms=4)
axes[0].set_ylabel(r'$10^6\,(\delta\dot\theta-m\,\delta\theta)$')
axes[1].set_xlabel(r'$10^4\,\delta\theta$',labelpad=1)
groups(f,[key(black,'$y_{38}$','','o')],[key(blue,r'$W^u(p_\gamma)$','--'),key(red,r'$W^s(p_\gamma)$',':')],(1,2),(.3,.7),('Stored approximation','Numerical'),9)
f.text(.5,.935,rf'$\gamma_* \approx {g0:.12f}$',ha='center')
save(6,f,dict(tangencies=F,panels=G,shear=m,numerical_gap=diff[:,40]))
# Supplement, derivative enclosures for the two tangencies.
ranges=[('51.97','54.92'),('59.57','59.64'),('-0.30212','-0.30210'),('-0.22426','-0.22414')]
assert len(ranges)>=4 and all(float(a)<float(b)<0 for a,b in ranges[2:4])
lines=[r'\begin{tabular}{@{}c@{\ }c@{\quad}l@{\quad}c@{\quad}c@{}}',r'\hline',r'$n$ & $k$ & $\gamma_*$ (center) & $\Delta_{\vartheta\vartheta}$ & $\Delta_\gamma$\\\hline']
for i,r in enumerate(F):
 lines+=['% '+r['source']+'; supplement derivative enclosures',f"{i+1} & {r['node']} & {r['gamma']} & "+' & '.join('$['+','.join(ranges[a])+']$' for a in [i,i+2])+r' \\']
lines.extend([r'\hline',r'\multicolumn{5}{l}{$\gamma_*$ lies within $'+F[0]['gamma_radius'].replace('e-',r'\times10^{-')+r'}$ of the listed center.}\\',r'\end{tabular}'])
(out/'table4.tex').write_text('\n'.join(lines),encoding='utf8')