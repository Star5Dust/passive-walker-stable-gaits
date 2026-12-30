from style import *
from scipy.integrate import solve_ivp
sans(9,8.6) # printed at 1.09 of this size
g=.0165
p='thm1_stable_gaits/code/pair.py'
A=np.array(ast.literal_eval(re.search(r'A=np.array\((.*?)\)',read(p))[1]))
Q=fixed(g,True)
def trace(t):
 x=(1-t)*A+t*Q
 a,v=state(*x,g)
 def zero(t,y):return y[2]-2*y[0]
 sol=solve_ivp(lambda t,y:rhs(*y,g),(0,5),[a,v,2*a,(1-np.cos(2*a))*v],events=[zero,lambda t,y:y[0],lambda t,y:y[2]],rtol=2e-12,atol=1e-14,method='DOP853',dense_output=True,max_step=.035)
 (_,down,up),normal,phi=sol.t_events
 return x,sol,down,up,normal[0],phi[0]
def diff(t):
 z=trace(t);return z[2]-z[4]
mid=brentq(diff,0,1,xtol=1e-14)
f=plt.figure(figsize=(5,7.3))
grid=f.add_gridspec(3,1,left=.125,right=.963,top=.893,bottom=.075,hspace=.41)
axes=[]
for row in grid:
 pair=row.subgridspec(2,1,hspace=.13,height_ratios=[1,.72])
 axes.append([f.add_subplot(cell) for cell in pair])
D=dict(source=p+' A to numerical Q; main text eq:height and prop:rules',gamma=g,events=[])
for j,((ax,foot),t) in enumerate(zip(axes,[0,1,mid])):
 x,sol,d,T,n,b=trace(t)
 assert sol.sol(d)[3]-2*sol.sol(d)[1]<0<sol.sol(T)[3]-2*sol.sol(T)[1]
 if j==2:assert abs(n-d)+abs(d-b)<1e-10
 a=d if sol.sol(d)[0]<-1e-10 else T
 assert (a!=T)==(j==1)
 ts=np.unique(np.r_[np.linspace(0,T,801),d,b]);y=sol.sol(ts)
 ax.axhline(0,color='#aaaaaa',lw=.65)
 ax.plot(ts,y[2]-2*y[0],'--',color=blue)
 ax.plot(ts,y[0],':',color=red,lw=1.35)
 ax.plot([0,d,T],[0]*3,'o',mfc='white',mec=blue,ms=4)
 ax.plot(n,0,'x',color=red,ms=5)
 H=2*np.sin(y[2]/2)*np.sin((y[2]-2*y[0])/2)
 foot.axhline(0,color='#aaaaaa',lw=.65)
 foot.plot(ts,H,'-.',color=gray,lw=1.1)
 foot.fill_between(ts,H,0,where=H<0,color='#bbbbbb',interpolate=True)
 foot.set_ylabel('$H$',rotation=0,labelpad=3)
 foot.set_yscale('asinh',linear_width=.00035)
 foot.set(ylim=(-.0035,.075),yticks=[-.001,0,.05],yticklabels=['\u22120.001','0','0.05'])
 foot.minorticks_off()
 assert H.min()>-.0035 and H.max()<.075

 ax.set(ylim=(-.31,.31),yticks=[-.2,0,.2])
 ax.tick_params(bottom=False,labelbottom=False)
 for v in [ax,foot]:
  v.set(xlim=(-.035,4.33),xticks=range(5))
  for time in sorted({a,T}):v.axvline(time,color=gray,ls='--',lw=.8,zorder=1)
 for time,label in ([(T,'(a), (b)')] if a==T else [(a,'(a)'),(T,'(b)')]):
  ax.annotate(label,(time,.194),(0,0),textcoords='offset points',ha='center',fontsize=9,backgroundcolor='white')
 ax.set_title('first down-crossing '+['before','after','at'][j]+' mid-stance',fontsize=9,pad=5)
 ax.annotate('$T$',(T,0),(7,4),textcoords='offset points')
 ax.annotate('$t_1$' if j!=2 else '$t_1=t_0$',(d,0),(-12 if j==0 else 17,10),ha='center',textcoords='offset points')
 if j!=2:
  ax.annotate('$t_0$',(n,0),(10 if j==0 else -10,-10 if j==0 else -16),ha='center',textcoords='offset points')
  loc=(b+d)/2
  foot.annotate('below slope',(loc,np.interp(loc,ts,H)*.8),(.94,-.0012),ha='center',fontsize=9,arrowprops=dict(arrowstyle='-',lw=.7,color=gray))
 intervals=[0,d,T] if j==2 else [0,min(d,b),max(d,b),T]
 signs=[]
 for l,r in zip(intervals,intervals[1:]):
  th,_,ph,_=sol.sol((l+r)/2)
  signs.append('+' if 2*np.sin(ph/2)*np.sin((ph-2*th)/2)>0 else '-')
 D['events'].append(dict(xr=x,t0=n,t1=d,T=T,t_phi=b,rule_a=a,rule_b=T,H_sign=signs))
hkey=key(blue,r'$h=\phi-2\theta$','--','o');hkey.set_mfc('white')
f.legend(handles=[hkey,key(red,r'$\theta$',':','x'),key(gray,r'$H=2\sin(\phi/2)\,\sin(h/2)$','-.')],loc='upper center',ncol=3,title='Numerical trajectories (asinh scale for $H$)',title_fontsize=9)
foot.set_xlabel('$t$',labelpad=1)
save(2,f,D)
