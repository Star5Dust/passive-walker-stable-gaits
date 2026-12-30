import sys,time,json,hashlib
from pathlib import Path
mode=sys.argv[1]
out=Path(sys.argv[2])
base=Path(__file__).resolve().parent
root=base.parent
stamp=hashlib.sha256((root/'out/programs.sha256').read_bytes()).hexdigest() if mode!='check' else ''
V=720
class Budget(Exception):pass
def batch(tag,label,est=2):
    global total,used
    print(json.dumps([tag,label,est,time.process_time(),V]),flush=True)
    if tag!='done':
        total,used,stop=json.loads(input())
        if stop:raise Budget(stop+' '+label)
def verify(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,'SHA '+p.name
hashes={n:h for h,n in (row.split() for row in (root/'inputs.sha256').read_text().splitlines())}
assert len(hashes)==7
for name,h in hashes.items():verify(base/name,h)
import numpy as np,numba,scipy,flint
versions=[sys.version.split()[0],np.__version__,numba.__version__,scipy.__version__,flint.__version__]
print(versions,file=sys.stderr)
assert versions==['3.13.5','2.1.3','0.61.0','1.15.3','0.9.0']
import maps as m
assert (m.A_,m.H_,m.F_,m.G_,m.K_,m.ILO,m.IHI,m.ee,m.dd)==((.2507425,-.0006493,-.0000267),(.04024655,-.0010749,-.0000474),(.54747,-.06766,.01353,-.00742,.00352),(10.45,-3.45,1.55,-.55),(24.,-6.5,2.5),-.0045,.023,.00032,.0016)
if mode=='check':
    batch('done','SHA7+versions+chart')
    sys.exit()
import cellB as cb,strictCD as cd,fl,cellmap,difflib
def compile_all(tag):
    for name in ['jet','flow','run','maps','Pf','cell','runB','cellB','edges']:
        batch(tag,name,300)
        T,M=m.T2,m.M2
        x=np.zeros((2,10));x[0,0]=.25
        w=np.full(3,.0001)
        args=(.25,.04,.1,.0001,.0001,.0001,2,T,M)
        if name=='jet':
            m.jm(x,x,T);m.ja(x,x);m.js(x,1.);m.jc(x,1.);m.comp(x,np.ones(4),np.ones(4),2,T)
            m.sincos(x,2,T);m.jinv(x,2,T);m.jsqrt(x,2,T);m.tight(x,x.copy(),w,M);cb.tightB(x,x.copy(),w,M)
        elif name=='flow':
            y=np.zeros((4,2,10));cf=np.zeros((4,2,18,10))
            m.picard(y,x,.1,2,T);m.coefs(y,x,2,T,16,cf);m.hval(cf[0],.1,.1);m.horner(cf[0],x,T)
        elif name in ('run','runB'):
            getattr(cb,name)(np.zeros((2,4,2,10)),np.zeros((2,2,10)),2,T,16,.35,0.,True,w,M)
        elif name=='maps':
            m.var(0,.25,.01,10);m.sgam(x,T);m.poly(m.A_,x,T);m.curve(x,x,2,T)
            y=m.start(x,x,x,x,2,T);m.finish(y,x,x,2,T);cellmap.clipu(x,x,x,2,T)
        elif name=='Pf':
            fl.Pf(.25,.04,.1,np.empty(8));fl.tuf(.25,.04,.1)
        elif name=='cell':
            cb.cell(*args,np.empty(18));cb.cells(np.zeros((0,2)),.001,.001,.1,.1,2,T,M)
        elif name=='cellB':cb.cellB(*args,np.empty(30))
        else:cd.edges(np.zeros((1,2)),np.zeros((1,18)),np.zeros((1,1),np.int64),1,1,.13,.093,.065,.0465)
if mode=='compile':
    old=(base/'rj.py').read_text().split('def tight(')[1]
    new=(base/'cellB.py').read_text().split('def tightB(')[1].split('def cellB(')[0].rsplit('@njit',1)[0]
    (base/'monitor.diff').write_text(''.join(difflib.unified_diff(('def tight('+old).splitlines(True),('def tightB('+new).splitlines(True),'rj.py','cellB.py',n=200)))
    compile_all('S1compile')
    batch('done','compile complete')
    sys.exit()
if mode=='first':
    from checks import first
    first(out,batch,versions,stamp)
    batch('done','first complete')
    sys.exit()
assert mode in ('main','part','arb','smoke1','smoke2')
import pipeline
action=pipeline.perform(sys.modules[__name__])
batch('done',action or 'finish')
