from style import *
from flint import arb
from contextlib import redirect_stdout
import io
base='thm1_stable_gaits/'
def nodes(name):return ast.parse(read(base+'code/'+name+'.py')).body
def extract(name,keys):
 for n in nodes(name):
  if isinstance(n,ast.FunctionDef) and n.name in keys or isinstance(n,ast.Assign) and getattr(n.targets[0],'id','') in keys:
   exec(compile(ast.Module([n],[]),name,'exec'),globals())
extract('d4',['coef','chart','eps'])
extract('strip',['inside'])
extract('pair',['A','B'])
I=ast.literal_eval(re.search(r'np.clip\(t,(.*)\)',read(base+'code/d4.py'))[1])
L=ast.literal_eval(re.search(r'l,h=(\(.*?\)) if local',read(base+'code/strip.py'))[1])
def boxes(s):return np.array(ast.literal_eval('['+s.splitlines()[0].replace('N box ','').replace(' L box ',',')+']'))
with redirect_stdout(io.StringIO()) as buf:inside()
bounds=boxes(read(base+'logs/strip.txt'))
assert np.max(abs(bounds-boxes(buf.getvalue())))<1e-6
c=float(re.search(r'r-dr<([\d.]+)',read(base+'code/d4.py'))[1])
R=np.array([.19,.32,.016,.109])
xl,xh,yl,yh=R
@njit(cache=True)
def region(X,g,C):
 a,h,f,b,k=C
 W=np.zeros(len(X))
 for i in range(len(X)):
  x,r=X[i]
  if not (xl<x<xh and yl<r<yh):continue
  if r<c:W[i]=1;continue
  y=state(x,r,g)
  for j in range(80):
   y=step(*y,g,.025)
   assert np.isfinite(y[0])
   x,r=xr(*y,g)
   t=x-a;T=min(max(t,I[0]),I[1])
   u=r-h+f*T-b*T*T/(1+k*T)
   if abs(u)>eps:
    W[i]=(-1)**j*u<0
    break
   if not I[0]<t<I[1]:break
  else:W[i]=-1
 return W
f=plt.figure(figsize=(6.3,2.65))
ax=np.array([[f.add_axes([x,.265,.169,.58]) for x in row] for row in ((.066,.562),(.306,.802))])
for v in ax.flat:
 v.tick_params(pad=2,length=2.5,labelsize=7.5)
 v.set_ylabel('$r$',rotation=0,labelpad=0)
 v.yaxis.set_label_coords(-.12,1.015)
D=dict(panel_source='main text J lower bound, numerical post-tangency sample; pair.py A,B at lower bound',R=R,R_source='main text eq:R',source=base+'code/d4.py coef,eps,cut, strip.py test & inside, logs/strip.txt line 1, pair.py A,B',coef=coef,e=eps,I=I,L=L,c=c,global_boxes=bounds,A=A,B=B,panels=[])
for j,g in enumerate([.0165,.019]):
 a,h,b,k,l=C=chart(scale(g))
 p,q=fixed(g),fixed(g,True)
 assert list(region(np.array([p,q]),g,C))==[1,0]
 xx,yy=np.meshgrid(np.linspace(xl,xh,602),np.linspace(yl,yh,602))
 W=region(np.c_[xx.ravel(),yy.ravel()],g,C).reshape(xx.shape)
 D['panels'].append(dict(gamma=g,chart=C,numerical_P=p,numerical_Q=q,unresolved=int((W<0).sum())))
 main,zoom=ax[:,j]
 main.contourf(xx,yy,W,[.5,1.5],colors=['#e6e6e6'])
 main.contour(xx[1:-1,1:-1],yy[1:-1,1:-1],W[1:-1,1:-1],[.5],colors=[gray],linestyles='--',linewidths=.8)
 main.axhline(c,color=green,lw=.8)
 main.set(xlim=(xl,xh),ylim=(yl,yh),xticks=[.19,.25,.32],yticks=[.02,.05,.08,.10])
 main.spines[:].set_visible(True)
 f.text(.274+.496*j,.936,rf'$\gamma={g}$',ha='center',fontsize=10)
 zoom.set_title('detail',fontsize=8,pad=4)
 main.text(.195,.021,r'$W_\gamma$  ($r<r_*$)',fontsize=8)
 main.text(.276,.064,r'$W_\gamma$'+'\n'+r'$r\geq r_*$',ha='center',fontsize=8)
 main.plot(*q,'x',color=gray);main.annotate('$Q$',q,(6,-4),textcoords='offset points')
 z=state(*A,g);pts=[]
 for i in range(500):
  z=step(*z,g,.008)
  if not np.isfinite(z[0]):break
  pts.append(xr(*z,g))
 assert len(pts)==500
 pts=np.array(pts[200:])
 assert len(pts)>0
 def sign_at(z,dt):
  y=state(*z,g)
  for m in range(80):
   y=step(*y,g,dt)
   x,r=xr(*y,g)
   t=np.clip(x-a,*I)
   u=r-h+b*t-k*t*t/(1+l*t)
   if abs(u)>eps:return (-1)**m*np.sign(u)
   assert I[0]<x-a<I[1]
  return 0
 assert np.all((pts>[xl,yl]) & (pts<[xh,yh]))
 mask=region(pts,g,C)
 high=pts[:,1]>=c
 signs=np.array([sign_at(z,.004) for z in pts[high]])
 assert np.all(abs(signs)==1) and np.array_equal(mask[high],signs<0)
 audit=dict(returns=len(pts),above=int(high.sum()),outside=int(sum(signs>0)))
 D['panels'][-1]['membership']=audit
 if j:
  assert g>max(t['gamma'] for t in folds())
  # Bracket the boundary between two nearby plotted returns above the seam.
  inside_pts=pts[high][signs<0];outside_pts=pts[high][signs>0]
  dist=np.linalg.norm(inside_pts[:,None]-outside_pts,axis=2)
  ii,oo=np.unravel_index(dist.argmin(),dist.shape)
  left,right=inside_pts[ii],outside_pts[oo]
  audit.update(inside_sample=left,outside_sample=right)
  for _ in range(38):
   mid=(left+right)/2
   if sign_at(mid,.004)<0:left=mid
   else:right=mid
  z=(left+right)/2
  y=state(*z,g);errors=[]
  for _ in range(10):
   y=step(*y,g,.004)
   errors.append(np.linalg.norm(xr(*y,g)-p))
  audit.update(boundary=z,distance_to_P1=errors)
  assert min(errors)<1e-7,errors
 main.scatter(*pts.T,s=2,color=gray)
 zoom.set(xlim=(a-.0026,a+.0026),ylim=(h-.00195,h+.00195),xticks=np.round(a,3)+np.array([-.002,.002]),yticks=np.round(h,3)+np.array([-.001,0,.001]))
 for v in [main,zoom]:
  for rng,col,width in [(I,blue,1.1),(L,red,.8)]:
   t=np.linspace(*rng,201);r=h-b*t+k*t*t/(1+l*t)
   v.plot(a+np.r_[t,t[::-1],t[0]],np.r_[r-eps,r[::-1]+eps,r[0]-eps],color=col,lw=width)
  v.plot(*p,'o',mfc='white',mec=gray,ms=4)
  v.set_xlabel('$x$',labelpad=0)

 zoom.annotate(r'$p_\gamma$',p,(7,11),textcoords='offset points')
 if not j:main.plot(*np.array([A,B]).T,'s',ms=3,color=black)
point=key(gray,r'$p_\gamma$','','o');point.set_mfc('white')
items=[key(blue,'$A$'),key(red,'$L$'),key(green,r'$r=r_*$'),key(black,'$R$'),key(black,'period 2','','s')]
items+=[key(gray,'$W_\\gamma$','--'),key(gray,'orbit','','.'),point,key(gray,'Q','','x')]
for x,title,entries in [(.29,'Proved',items[:5]),(.785,'Numerical',items[5:])]:
 f.legend(handles=entries,ncol=len(entries),loc='lower center',bbox_to_anchor=(x,0),columnspacing=1,handlelength=1.4,handletextpad=.4,borderpad=.22)
 f.text(x,.099,title,fontsize=8,weight='bold',ha='center')
save(3,f,D)
