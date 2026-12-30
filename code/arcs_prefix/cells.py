"""Rebuild the retained cells of the interface computation and compare them with the stored list.

Run from the distribution root:   python -B arcs_prefix/cells.py
The script copies thm2_horseshoe/code and the stored second family of Taylor models (thm2_horseshoe/logs/ext_c2.npz)
into a temporary workspace, runs code/link.py there (as the target "fresh" of run.py does, but on the stored models),
and compares the set of cell indices that link.py retains at n = 3072 with the stored list thm2_horseshoe/logs/link.npz.
It writes logs/cells.npz (the rebuilt cells, sorted) and logs/link_rebuilt.txt in its own folder; the archive is not
changed.  Exit code 0 only if the two sets of cells are identical.  One process; about 10 s.  Do not run with -O.
"""
import hashlib,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
start=time.perf_counter()
if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):sys.exit('Enable assertions')
base=Path(__file__).resolve().parent
def find_root():
    # distribution root = the folder that contains thm2_horseshoe; in the code archive it is the parent of this folder
    for a in base.parents:
        for c in (a,a/'code'):
            if (c/'thm2_horseshoe/logs/ext_c2.npz').is_file():return c
    sys.exit('distribution root not found')
H=find_root()/'thm2_horseshoe'
env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',S0='1.1',SW='0.0625')
env.pop('PYTHONPATH',None)
for key in ('OPENBLAS','MKL','OMP','NUMBA','NUMEXPR','BLIS'):env[key+'_NUM_THREADS']='1'
(base/'logs').mkdir(exist_ok=True)
def digest(n,J):return hashlib.sha256((str(n)+'\n'+'\n'.join('%d %d'%ij for ij in J)).encode()).hexdigest()
with tempfile.TemporaryDirectory(dir=base) as tmp:
    d=Path(tmp)
    shutil.copytree(H/'code',d/'code');(d/'logs').mkdir();(d/'cache').mkdir()
    shutil.copyfile(H/'logs/ext_c2.npz',d/'logs/ext_c2.npz')
    env.update(NUMBA_CACHE_DIR=str(d/'cache'),TEMP=str(d/'cache'),TMP=str(d/'cache'),TMPDIR=str(d/'cache'))
    p=subprocess.run([sys.executable,'-B','code/link.py','4','3','link'],cwd=d,env=env,stdout=subprocess.PIPE,check=True)
    text=p.stdout.decode('utf-8').replace('\r\n','\n')
    rows=text.rstrip().splitlines()
    assert rows[-1]=='LINK PROVED' and 'outside 0 ' in rows[-2],'link.py did not finish'
    with np.load(d/'logs/link.npz') as z:
        n=int(z['n']);new=sorted(map(tuple,z['J'].tolist()));margin=float(z['M'].min())
(base/'logs/link_rebuilt.txt').write_text(text,encoding='utf-8',newline='\n')
with np.load(H/'logs/link.npz') as z:
    n0=int(z['n']);old=sorted(map(tuple,z['J'].tolist()))
assert len(set(new))==len(new) and len(set(old))==len(old),'repeated cells'
np.savez(base/'logs/cells.npz',n=n,J=np.array(new,dtype=np.int64))
# the stored log of link.py, without the last column (seconds)
strip=lambda t:[' '.join(r.split()[:-1]) if r[:1].isdigit() else r for r in t.replace('\r\n','\n').rstrip().splitlines()]
same_log=strip(text)==strip((H/'logs/link.txt').read_text(encoding='utf-8'))
same=n==n0 and new==old
print('rebuilt: n',n,'cells',len(new),'worst margin',margin,'sha256',digest(n,new))
print('stored:  n',n0,'cells',len(old),'sha256',digest(n0,old))
print('only rebuilt',len(set(new)-set(old)),'only stored',len(set(old)-set(new)))
print('log of link.py equal to the stored log apart from timings:',same_log)
print('CELL SETS IDENTICAL' if same else 'CELL SETS DIFFER','elapsed seconds',round(time.perf_counter()-start,2))
sys.exit(0 if same else 1)
