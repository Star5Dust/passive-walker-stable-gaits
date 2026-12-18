from branches import *
from matplotlib.patches import Arc
# Keep even the scripts of 8 pt math labels above 7.5 pt.
from matplotlib import _mathtext
_mathtext.SHRINK_FACTOR=.94
G,D=flips()
p='thm1_join/logs/check.txt'
line=next(x for x in read(p).splitlines() if x.startswith('start '))
x0=float(line.split('[[')[1].split()[0])
startg=float(re.search(r"arb\('(\.004)'\)",read('thm1_join/check.py'))[1])
a,b=.0165,.028
D.update(start=dict(source=p+' start; thm1_join/check.py arb(.004)',raw=line,gamma=startg,x=x0),fixed_branch=[startg,a],main=dict(source='main text J=[a,b]',interval=[a,b]),horse=horse(),tangencies=folds(),numerical='numerical iteration; thm3_branches/paper2/p4_crit.npy,p8_crit.npy')
assert b==D['horse']['gamma']
@njit(cache=True)
def sample(slopes):
 Y=np.full((len(slopes),120),np.nan)
 for i,g in enumerate(slopes):
  y=state(.2579,.035,g)
  for j in range(360):
   y=step(*y,g,.016)
   x,r=xr(*y,g)
   if not (.19<x<.32 and .016<r<.109):break
   if j>=240:Y[i,j-240]=x
 return Y
f,ax=plt.subplots(figsize=(6.3,3.6))
f.subplots_adjust(left=.10,right=.741,top=.65,bottom=.145)
slopes=np.unique(np.r_[np.linspace(.003,.029,901),np.linspace(.0175,.0195,600)])
Y=sample(slopes)
ax.scatter(np.repeat(slopes,120),Y.ravel(),s=.16,c='#999999',lw=0,rasterized=True)
D['sampled_slopes_with_returns']=int(np.isfinite(Y).any(1).sum())
gs=np.linspace(startg,a,321)
xs=np.array([fixed(g)[0] for g in gs])
assert abs(xs[0]-x0)<1e-8
ax.plot(gs,xs,color=black,lw=1)
ax.plot(startg,x0,'ko',ms=4)
for i,(g,states) in enumerate(branches(G)):
 z=states[:,:,0]
 ax.plot(g,z/scale(g[:,None]),c=[blue,green,red][i],lw=.85)
 if i>0:ax.plot(g[26],z[26,0]/scale(g[26]),['','^','s'][i],ms=2.7,color=[blue,green,red][i])
ax.set(xlim=(.003,.029),ylim=(.224,.291),yticks=[.23,.24,.25,.26,.27,.28,.29],xticks=[.004,.01,.0165,.022,.028],xlabel=r'$\gamma$',ylabel=r'$x=\theta/s$')
ax.set_xticklabels(['0.004','0.010','0.0165','0.022','0.028'])
band=f.add_axes([.10,.675,.641,.19],xlim=ax.get_xlim(),ylim=(0,1))
band.axis('off')
band.plot([a,a,b,b],[.54,.60,.60,.54],color=black)
band.text(.0185,.69,'attracting gaits of every period $2^j$, $j\\geq 2$\n(existence; one connected set of periodic points)',ha='center',fontsize=8)
band.axhline(.015,color='#aaaaaa',lw=.65)
for i,(g,xx) in enumerate(zip(G,[.012,.015,.0175,.020])):
 ax.plot([g,g],[.234,.236],color=black)
 ax.annotate(rf'$\gamma_{i+1}$',(g,.234),(xx,.229),ha='center',arrowprops=dict(arrowstyle='-',lw=.7))
for i,t in enumerate(D['tangencies']):
 g=t['gamma'];xx=[.0225,.0136][i]
 level=[.41,.32][i]
 band.plot(g,level,'D' if i else 'o',color=red,ms=3)
 band.annotate(f'tangency (period {i+1})',(g,level),(xx,.12),ha='center',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.7))
band.plot(b,.38,'s',color=blue,ms=4)
band.text(.0295,.38,'horseshoe\n(hyperbolic saddle set)',ha='left',va='center',fontsize=8)
for g in G[4:]:ax.plot([g,g],[.264,.269],ls='--',color=gray)
ax.annotate(r'$\gamma_5,\gamma_6,\gamma_\infty$'+'\nnumerical',(.01829,.267),(.010,.264),fontsize=8,ha='center',color=gray,arrowprops=dict(arrowstyle='-',ls='--',color=gray,lw=.7))
m=f.add_axes([.765,.415,.22,.30])
m.set_aspect('equal');m.axis('off')
def ray(p,t,length=1):
 return p+length*np.array([np.cos(np.deg2rad(t)),np.sin(np.deg2rad(t))])
def line(p,q,lw=1):m.plot(*np.array([p,q]).T,c=black,lw=lw)
def arc(p,r,t,u):m.add_patch(Arc(p,r*2,r*2,theta1=t,theta2=u,lw=.7))
o=np.zeros(2);h=ray(o,103);left=ray(o,166,1.05)
line(left,ray(o,-14,.48));line(left,left+[1.12,0],.65);arc(left,.54,-14,0)
line(o,ray(o,76,1.02),.65);line(o,h,1.6);line(h,ray(h,229),1.2)
arc(o,.51,76,103);arc(h,.36,229,283)
m.plot(*h,'ko',ms=5)
for x,y,s in [(-.06,.61,'theta'),(-.54,.48,'phi'),(-.37,.14,'gamma')]:m.text(x,y,'$\\'+s+'$')
m.set(xlim=(-1.1,.55),ylim=(-.14,1.1))
zoom=f.add_axes([.79,.15,.18,.18])
for j,g in enumerate(G[4:]):
 x=(g-.01828)*1e6
 zoom.plot([x,x],[0,.66],color=gray,lw=.8,ls='--')
 zoom.annotate(['$\\gamma_5$','$\\gamma_6$','$\\gamma_\\infty$'][j],(x,.66),([6,10,14][j],.91),ha='center',color=gray,fontsize=8,arrowprops=dict(arrowstyle='-',lw=.65,ls='--',color=gray))
zoom.set(xlim=(4,16),ylim=(0,1.18),xticks=[5,10,15],yticks=[])
zoom.spines.left.set_visible(False)
zoom.text(.5,1.09,r'$10^6(\gamma-0.01828)$',transform=zoom.transAxes,ha='center',fontsize=8)
proved=[key(black,r'$p_\gamma$','-','o'),key(blue,'period 2'),key(green,'period 4','-','^'),key(red,'period 8','-','s')]
numerical=[key(gray,'iterates','','.'),key(gray,'estimates','--')]
for x,items,title in [(.325,proved,'Proved'),(.81,numerical,'Numerical')]:
 f.legend(handles=items,title=title,title_fontproperties={'weight':'bold','size':8},ncol=len(items),loc='upper center',bbox_to_anchor=(x,1.01),handlelength=1.35,columnspacing=.85,handletextpad=.4,labelspacing=.12)
save(1,f,D)
