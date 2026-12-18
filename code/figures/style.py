import os,sys,time,json,re,ast,zipfile
from pathlib import Path
start=time.perf_counter()
root=Path(__file__).resolve().parents[1]
out=root/'figures/output'
out.mkdir(exist_ok=True)
P=root
for k in ('MKL','NUMBA','OMP','OPENBLAS','NUMEXPR'):os.environ[k+'_NUM_THREADS']='1'
os.environ['MPLCONFIGDIR']=str(root/'figures/.cache')
os.environ['NUMBA_CACHE_DIR']=str(root/'figures/.cache')
sys.dont_write_bytecode=True
import numpy as np
from numba import njit
from scipy.optimize import root as solve,brentq
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'cm','font.size':9,'legend.fontsize':8,'axes.linewidth':.7,'lines.linewidth':1,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False})
blue,red,green,gray,black='#0072B2','#D55E00','#009E73','#666666','#000000'
def read(p):
 b=(P/p).read_bytes();return b.decode('utf16' if b.startswith(b'\xff\xfe') else 'utf-8-sig')
def key(c,label,ls='-',m=None):
 return Line2D([],[],color=c,ls=ls,marker=m,label=label,ms=4)
def save(i,f,d):
 f.savefig(out/f'fig{i}.pdf',dpi=600)
 f.savefig(out/f'fig{i}.png',dpi=300)
 d['seconds']=round(time.perf_counter()-start,2)
 (out/f'fig{i}_data.json').write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')
 print(i,d['seconds'])
def scale(g):return (g/.018)**(1/3)
@njit(cache=True)
def state(x,r,g):
 a=x*(g/.018)**(1/3)
 return a,-np.sqrt(2*(r*a*a+1-np.cos(a-g)))
@njit(cache=True)
def xr(a,v,g):
 return a/(g/.018)**(1/3),(.5*v*v+np.cos(a-g)-1)/a**2
# Scalar specialization of style.py without the variational columns.
@njit(cache=True)
def rhs(a,v,p,w,g):
 b=np.sin(a-g)
 return v,b,w,b+(v*v-np.cos(a-g))*np.sin(p)
@njit(cache=True)
def add(y,k,h):
 return (y[0]+h*k[0],y[1]+h*k[1],y[2]+h*k[2],y[3]+h*k[3])
@njit(cache=True)
def rk(y,g,h):
 a=rhs(*y,g)
 b=rhs(*add(y,a,h/2),g)
 c=rhs(*add(y,b,h/2),g)
 d=rhs(*add(y,c,h),g)
 return add(add(add(add(y,a,h/6),b,h/3),c,h/3),d,h/6)
@njit(cache=True)
def step(a,v,g,dt=.01):
 y=(a,v,2*a,(1-np.cos(2*a))*v)
 for i in range(int(8/dt)):
  z=rk(y,g,dt)
  if y[2]<2*y[0] and z[2]>=2*z[0]:
   h=dt/2
   for j in range(4):
    b,w,p,q=rk(y,g,h)
    h-=(p-2*b)/(q-2*w)
   if b<0 and q>2*w:return -b,np.cos(2*b)*w
   break
  if abs(z[0])>1.5:break
  y=z
 return np.nan,np.nan
def fixed(g,q=False):
 def F(z):return np.array(xr(*step(*state(*z,g),g,.004),g))-z
 z=solve(F,[.26,.084] if q else [.251,.041],tol=1e-11).x
 assert max(abs(F(z)))<1e-9 and (z[1]>.05)==q,z
 return z
def horse():
 p='thm2_horseshoe/reference/v2_sets_summary.json'
 d=json.loads(read(p))
 assert d['ALL_VERIFIED'] and d['rg']>=5e-6
 return dict(source=p,gamma=d['gamma'],radius=5e-6)
def folds():
 ck='thm4_tangencies/snapshot/code/check.py'
 a,b,c=[re.search("A\\('("+x+")'\\)",read(ck))[1] for x in ('3e-14','2e-12','4e-12')]
 rows=[]
 for n in (1,2):
  p=f'thm4_tangencies/snapshot/snapshot/logs/fold{n}.npz'
  z=np.load(P/p);k=int(z['k'])//2
  rows.append(dict(source=p+' g,x[k//2], thm4_tangencies/snapshot/code/flow.py data; '+ck+' ga,aa,system; supplement',gamma=float(z['g']),node=k-n,center=z['x'][k],gamma_radius=a,theta_radius=b,node_radius=c))
 return rows
def flips():
 rows=[]
 for p in ['thm3_branches/paper1/runs/crit_output.txt','thm3_branches/paper1/runs/crit2_output.txt','thm3_branches/paper2/runs/crit4_output.txt']:
  row=next(x for x in read(p).splitlines() if x.startswith('gamma* in'))
  rows.append(dict(source=p,center=row.split('[')[1].split()[0],radius=row.split()[-1].rstrip(']')))
 p='thm3_branches/R082/cross.py'
 m=re.search(r"g=arb\('([\d.]+)'\)\+arb\(0,'([^']+)",read(p))
 rows.append(dict(source=p+' g',center=m[1],radius=m[2]))
 assert len(rows)==4,rows
 nums=[.018287271820,.018292085731] # Supplement, floating-point continuation
 gs=[float(r['center']) for r in rows]+nums
 gs.append(gs[-1]+(gs[-1]-gs[-2])**2/(2*gs[-2]-gs[-3]-gs[-1]))
 return np.array(gs),dict(flips=rows,numerical_track_16_32_and_geometric_limit=gs[4:],numerical_source='supplement, periods 16 and 32')



def groups(f,proved,numerical,cols,centers=(.27,.73),titles=('Proved','Numerical'),size=8):
 for title,items,n,x in zip(titles,(proved,numerical),cols,centers):
  f.legend(handles=items,title=title,title_fontproperties={'size':size,'weight':'bold'},
           ncol=n,loc='lower center',bbox_to_anchor=(x,.005),columnspacing=.95,
           handlelength=1.5,handletextpad=.45,labelspacing=.42)
