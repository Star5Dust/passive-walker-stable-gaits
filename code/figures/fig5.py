from branches import *
mpl.rcParams.update({'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9}) # about 8 pt at the printed width
G,D=flips()
# Evaluate the monodromy numerically on the same continuation as the curve.
def sample8(g,z):
 y=z[0]
 def cycle(y):
  for _ in range(8):y=step(*y,g,.004)
  return np.array(y)
 assert max(abs(cycle(y)-y))<1e-9
 h=1e-7
 M=np.array([(cycle(y+e)-cycle(y-e))/(2*h) for e in h*np.eye(2)]).T
 return [abs(y[0]-z[4,0])/2,g,np.trace(M),np.linalg.det(M)]
p='branches.py numerical continuation'
D.update(numerical=p+' a,g,tr,det; thm3_branches/paper2/p4_crit.npy,p8_crit.npy; style.py',intervals=[[i+1,i+2,2**(i+1)] for i in range(3)])
f,ax=plt.subplots(figsize=(5,2.52))
f.subplots_adjust(left=.13,right=.95,bottom=.39,top=.89)
def pos(g):return np.interp(g,G[:5],np.arange(5))
for i,(g,states) in enumerate(branches(G)):
 z=states[:,:,0]
 n=z.shape[1];a=abs(z[:,0]-z[:,n//2])/2
 if i==2:
  path=np.array([sample8(t,v) for t,v in zip(g[1:],states[1:])])
  assert np.isfinite(path).all() and abs(path[-1,2]+1+path[-1,3])<1e-4
  D['path']=path
 ax.plot(pos(g),a*1000,color=[blue,green,red][i],lw=1.35)
 ax.text(i+[.69,.61,.51][i],[5.2,3.2,1.8][i],f'period {n}',ha='center')
ax.plot(range(4),np.zeros(4),'ko',ms=4)
ax.plot(4,0,'o',mec=gray,mfc='white',ms=4)
ax.set(xlim=(-.12,4.13),ylim=(-.65,10.6),ylabel=r'$10^3 a$',xlabel=r'$\gamma$  (piecewise linear scale)')
ax.set_xticks(range(5),[f'{g:.6f}' for g in G[:5]])
for i in range(5):ax.text(i,11,rf'$\gamma_{i+1}$',ha='center')
inset=ax.inset_axes([.49,.47,.48,.5])
inset.plot((path[:,1]-G[2])*1e6,path[:,2]/(1+path[:,3]),'--',color=gray)
for v in [1,-1]:inset.axhline(v,color=black,lw=.6)
inset.set(xticks=[0,50,100],yticks=[-1,1],ylim=(-1.2,1.2))
inset.text(.52,.71,r'$\tau_8$',transform=inset.transAxes)
inset.text(.72,-.56,r'$10^6(\gamma-\gamma_3)$',transform=inset.transAxes,ha='center')
fifth=key(gray,r'$\gamma_5$','','o');fifth.set_mfc('white')
groups(f,[key(black,'branches'),key(black,'flips','','o')],[key(gray,r'$\tau_8$','--'),fifth],(2,2),(.29,.74),size=9)
save(5,f,D)
lines=[r'\begin{tabular}{clcl}',r'\hline','$i$ & $\\gamma_i$ (rounded) & Parent period & Attracting branch '+r'\\\hline']
for i,r in enumerate(D['flips'],1):
 lines.append('% '+r['source']+'; '+r['center']+' +/- '+r['radius'])
 if i==3:lines.append('% period 8: birth, regular and crossing certificates')
 branch='$'+rf'{2**i}$ on $(\gamma_{i},\gamma_{i+1})$' if i<4 else '---'
 lines.append(f'{i} & {G[i-1]:.13f} & {2**(i-1)} & '+branch+r' \\')
(out/'table3.tex').write_text('\n'.join(lines+[r'\hline',r'\end{tabular}']),encoding='utf8')