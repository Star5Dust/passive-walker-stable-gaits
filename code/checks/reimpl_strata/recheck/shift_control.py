"""Negative control for item 4 of stage 1. The source of checks.first is used as it stands, reduced to item 4 and 25 cells.
The error is put into the output of cellB: the center and both ends of R' are moved by 0.01, in one cell per run."""
import os,sys,time,inspect,ctypes,tempfile
from pathlib import Path
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)
H=Path(__file__).resolve().parent;C=H.parent/'code';sys.path.insert(0,str(C));os.chdir(C)
t0=time.process_time()
import checks,numeric,numpy as np
src=inspect.getsource(checks.first)
def rep(a,b):
    global src
    assert src.count(a)==1,a;src=src.replace(a,b)
i=src.index("    batch('S1','t2',45)");j=src.index("    for item in (3,4,5,6):");src=src[:i]+src[j:]   # without t2
rep('for item in (3,4,5,6):','for item in (4,):');rep('4:200','4:25');rep('4:160','4:20')
k=src.index("    batch('S1','7')");src=src[:k]+'    return valid,neg\n'
ns=vars(checks);exec(compile(src,'first_item4','exec'),ns);first=ns['first']
orig=numeric.cb.cellB;state=dict(n=0,at=None,log=[])
def cellB(*a):
    c=orig(*a);J=a[-1];t=state['n'];state['n']+=1
    state['log'].append((c,float(2*J[21])))
    if state['at'] is not None and t==state['at']:
        J[[1,16,17,20]]+=.01        # R': center, lower end, upper end, midpoint for the cell
    return c
numeric.cb.cellB=cellB
tmp=tempfile.TemporaryDirectory();out=Path(tmp.name)
def go(at):
    state.update(n=0,at=at,log=[])
    try:return 'ok',first(out,lambda *a:None,[])
    except AssertionError as e:
        import traceback;tb=traceback.extract_tb(e.__traceback__)
        return 'err',str(e),state['n']-1,tb[-1].name
base=go(None);log=state['log'];print('no shift:',base[0],'valid cells',base[1][0],'of these with R\' narrower than 0.01',len(base[1][1]))
hit=0
for t in range(25):
    r=go(t);c,w=log[t]
    print(t,'cellB returns',c,"R' width %.5f"%w,r[:4] if r[0]=='err' else 'ok, no error')
    hit+=r[0]=='err' and r[1]=="R' outside enclosure" and r[2]==t and r[3]=='contains'
print('errors raised by contains in the shifted cell',hit,'/ 25');print('CPU',time.process_time()-t0)
