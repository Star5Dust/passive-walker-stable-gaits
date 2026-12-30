from style import *
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerPatch
from matplotlib.patches import FancyArrowPatch
sans(10,9.6) # printed at 0.96 of this size
def arrow(c,style,label):return FancyArrowPatch((0,0),(1,0),arrowstyle=style,color=c,lw=1,label=label)
def draw(legend,orig_handle,xdescent,ydescent,width,height,fontsize):
 y=height/2-ydescent
 return FancyArrowPatch((-xdescent,y),(width-xdescent,y),shrinkA=0,shrinkB=0,mutation_scale=fontsize,arrowstyle=orig_handle.get_arrowstyle())
Legend.update_default_handler_map({FancyArrowPatch:HandlerPatch(patch_func=draw)})
dashdot=(0,(5,1.5,1.2,1.5))
src='thm2_horseshoe/code/hsets_g028.json'
H=json.loads(read(src))
D=dict(source=src,sets=H,parameter=horse(),vertices={})
g=D['parameter']['gamma']
f,ax=plt.subplots(figsize=(5,3.85))
f.subplots_adjust(left=.17,right=.97,top=.965,bottom=.33)
for i,h in H.items():
 a,b=h['al'];c,d=h['be']
 mat=np.array(h['A'])
 v=np.array([h['zr']+mat@[x,y] for x,y in [(a,c),(a,d),(b,d),(b,c)]])
 D['vertices'][i]=v
 z=np.vstack([np.linspace(l,r,251) for l,r in zip(v,np.roll(v,-1,0))])
 im=np.array([step(x,y-x,g,.005) for x,y in z])
 assert np.isfinite(im).all()
 im[:,1]+=im[:,0]
 ax.fill(*im.T,fc=['#eeeeee','#cccccc'][int(i)],ec=gray,ls=['--',':'][int(i)],lw=1,zorder=1)
 ax.add_patch(plt.Polygon(v,fill=False,ec=blue,lw=1.2,zorder=3))
 center=v.mean(0)
 for j in range(2):
  ax.annotate('',center+mat[:,j]*[.004,.006][j],center,arrowprops=dict(arrowstyle=['->','-|>'][j],lw=1,color=[red,green][j],shrinkA=0,shrinkB=0),zorder=5)
 ax.text(*([.302,.0154] if i=='0' else [.264,.0025]),'$N_'+i+'$',ha='center')
v,w=D['vertices'].values()
gap=D['gap']=[w[3],w[2],v[1],v[0]]
D['outer']=[*w[:3],*v[1:],v[0],w[3]]
# The other two sides of G are the sides of N_1 and N_0 drawn above.
for e in (gap[1:3],gap[3:]+gap[:1]):ax.plot(*np.array(e).T,color=black,lw=1.2,ls=dashdot,zorder=3)
ax.text(*(np.mean(gap,0)-[.002,0]),'$G$',ha='center')
for j in range(2):
 a,b=state(*fixed(g,bool(j)),g)
 ax.plot(a,a+b,'x',color=gray,zorder=6)
 ax.annotate([r'$p_\gamma$','$Q$'][j],(a,a+b),((5,-6) if not j else (-12,5)),textcoords='offset points')
ax.set(xlim=(.247,.323),ylim=(-.009,.028),xlabel=r'$\theta$',ylabel=r'$\theta+\dot\theta$')
groups(f,[key(blue,'h-sets'),key(black,'gap',dashdot),arrow(red,'->','exit'),arrow(green,'-|>','stable')],[key(gray,'$P(N_0)$','--'),key(gray,'$P(N_1)$',':'),key(gray,'fixed points','','x')],(2,2),(.26,.74),size=10)
from decimal import Decimal, getcontext
getcontext().prec=60
D['exact_vertices_decimal']={}
for i,h in json.loads(read(src),parse_float=Decimal).items():
 a,b=h['al'];c,d=h['be']
 D['exact_vertices_decimal'][i]=[[str(z+row[0]*x+row[1]*y) for z,row in zip(h['zr'],h['A'])] for x,y in [(a,c),(a,d),(b,d),(b,c)]]
 assert np.allclose(np.array(D['exact_vertices_decimal'][i],float),D['vertices'][i],atol=1e-16,rtol=0)
save(4,f,D)