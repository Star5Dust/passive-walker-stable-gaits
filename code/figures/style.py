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
def sans(size,ticks):
 # Arial for words, Computer Modern for formulas; sizes in pt before scaling in the paper.
 mpl.rcParams.update({'font.family':'Arial','font.size':size,'legend.fontsize':size,'xtick.labelsize':ticks,'ytick.labelsize':ticks})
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
def starts():return json.loads((Path(__file__).resolve().parent/'fig1_start.json').read_text(encoding='utf8'))
def groups(f,proved,numerical,cols,centers=(.27,.73),titles=('Proved','Numerical'),size=8,top=.18):
 for title,items,n,x in zip(titles,(proved,numerical),cols,centers):
  f.legend(handles=items,title=title,title_fontproperties={'size':size,'weight':'bold'},
           ncol=n,loc='upper center',bbox_to_anchor=(x,top),borderaxespad=0,borderpad=.1,columnspacing=.95,
           handlelength=2,handletextpad=.45,labelspacing=.42)
