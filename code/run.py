"""Run from the distribution root. No proof module is imported into this process."""
from pathlib import Path
import ast, argparse, json, os, subprocess, sys, tempfile, time
root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("target",choices="thm1 join sets thm2 link fresh sample reverse isolation AB E CD CD0685 interface archived prefix strata recheck counts windows slope direct direct-part".split())

mode = parser.parse_args().target
if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
    sys.exit('Enable assertions')
os.environ.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',
                  S0='1.1', SW='0.0625')
os.environ.pop("PYTHONPATH",None)
for key in ('OPENBLAS','MKL','OMP','NUMBA','NUMEXPR','BLIS'):
    os.environ[key+'_NUM_THREADS']='1'
def step(where,command,output=None,marker=None):
    d=root/where
    (d/'logs').mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    print(where,command,flush=True)
    args=[sys.executable,'-B',*command.split()]
    if output:
        p=d/output
        with p.open('wb') as log:
            subprocess.run(args,cwd=d,stdout=log,check=True)
        s=p.read_text(encoding='utf-8')
        if marker and marker not in s:
            sys.exit('Missing '+marker+' in '+str(p))
        print(s.rstrip().splitlines()[-1],flush=True)
    else:
        subprocess.run(args,cwd=d,check=True)
    print(round(time.perf_counter()-t,2),'s',flush=True)
    if output:
        if command.startswith('code/graph'): assert s.splitlines()[-2].startswith('128 ')
        if command.startswith('code/build'): assert s.startswith('3432 ')
        if command.startswith('code/link'): assert 'outside 0 ' in s.splitlines()[-2]
        if command.startswith('code/reverse'):
            summary=json.loads((d/'logs/v2_sets_summary.json').read_text())
            assert summary['ALL_VERIFIED'] and summary['boxes_ok']==int(s.splitlines()[-1].split()[0])
            x,y,a,b=ast.literal_eval(s.split('hull x,r ')[-1])
            assert .19<x<y<.32 and .016<a<b<.109
def check_slabs(path):
    rows=path.read_text(encoding='utf-8').splitlines()
    assert len(rows)==34 and rows[-1].startswith('slabs 33 unresolved slabs 0 ')
    for row in rows[:-1]:
        assert ' PASS ' in row
        margins=ast.literal_eval(row.split(' PASS ')[1].split(']')[0]+']')
        assert len(margins)==4 and min(margins)>0
    print(path.name,'33 slabs PASS')

def fresh():
    import shutil
    import numpy as np
    start=time.perf_counter()
    h=root/'thm2_horseshoe'
    status='FAILED'
    same='unknown'
    try:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d=Path(tmp)
            shutil.copytree(h/'code',d/'code')
            step(d,'../isolation_long/code/grid_ext.py 4 3 cover','logs/cover.txt','bmin')
            with np.load(d/'logs/ext_c2.npz') as new, np.load(h/'logs/ext_c2.npz') as old:
                assert set(new.files)=={'keys','p','stats'} and len(new['keys'])==2061
                assert all(np.isfinite(new[k]).all() for k in new.files)
                same=set(new.files)==set(old.files) and all(
                    new[k].dtype==old[k].dtype and np.array_equal(new[k],old[k])
                    for k in new.files)
            step(d,'code/link.py 4 3 link','logs/link.txt','LINK PROVED')
            if not same:
                sys.exit('extended model mismatch')
        status='PASS'
    finally:
        print(f'fresh {status} models_equal={same} elapsed={time.perf_counter()-start:.2f}s',flush=True)

def main():
    H='thm2_horseshoe'
    R='checks/reimpl_thm1'
    if mode=='fresh':return fresh()
    if mode=='prefix':
        return step('arcs_prefix','verify.py','logs/stdout.txt','ALL STEPS AS EXPECTED')
    if mode=='strata':
        return step('strata','e1.py')
    if mode=='recheck':
        for script,name in [('check','graph'),('count','count'),('spot','spot')]:
            step('checks/strata',script+'.py','logs/'+name+'.log')
        return
    if mode=='counts':
        step('checks/necklaces','count_check.py','logs/output.txt','ALL CHECKS PASSED')
        return step('checks/necklaces','count_patterns.py','logs/patterns.txt','ALL CHECKS PASSED')
    if mode in ('direct','direct-part'):
        # Lemmas 6.20 and 6.23 without map.npz. Stored results of the same programs are reused.
        d='checks/reimpl_strata'
        kind='main' if mode=='direct' else 'part'
        if not (root/d/'out/first.ok').exists():
            step(d,'code/run.py compile')
            step(d,'code/run.py first')
        step(d,'code/run.py '+kind)
        if kind=='main':
            rows=(root/d/'out/summary.txt').read_text(encoding='utf-8')
            assert 'Proposition L PASS ' in rows and 'Proposition A PASS ' in rows
        return step(d,'code/compare_reference.py '+kind,'logs/compare.txt','ALL EQUAL TO REFERENCE')
    if mode in ('windows','slope'):
        return step('exploration/'+mode,'scan.py' if mode=='windows' else 'run.py')
    if mode=='thm1':
        step('thm1_stable_gaits','run_all.py','run.txt','ALL CHECKS PASSED')
        assert (root/'thm1_stable_gaits/logs/build.txt').read_text().startswith('1053 ')
    elif mode=='join':
        step('thm1_join','left_end.py','logs/left_stdout.txt','PASS logs/left_end.txt')
        assert (root/'thm1_join/logs/left_end.txt').read_text().splitlines()[-1]=='PASS'
        step('thm1_join','check.py','logs/stdout.txt','PASS logs/check.txt')
    elif mode=='reverse':
        step(H,'code/reverse_incl.py','logs/reverse.txt','24037 boxes; 13134 with a successor; 7174 box parts with successor and possible predecessor; outside int R: 0 ;')
    elif mode in ('thm2','sample','link','sets'):
        if mode in ('thm2','link'):
            step(H,'code/link.py 4 3 link','logs/link.txt','LINK PROVED')
        if mode=='link':return
        for kind in (['gap'] if mode=='sample' else ['sets'] if mode=='sets' else ['sets','gap']):
            stem='sample' if mode=='sample' else 'v2_'+kind
            opts='--nx0 96 --ny0 48' if kind=='gap' else ''
            opts+=' --sample 4608 --procs 1' if mode=='sample' else ' --procs 4 --cover 0.027995,0.028005'
            step(H,'code/verify2.py code/hsets_g028.json 0.028 5.00001e-6 '+kind+' logs/'+stem+'.jsonl '+opts,'logs/'+stem+'.txt')
            data=json.loads((root/H/'logs'/(stem+'_summary.json')).read_text())
            if mode=='sample':
                if data['evaluations']!=1 or data['unresolved']:sys.exit('sample failed')
                print('Sample only')
            elif data['ALL_VERIFIED'] is not True or data['unresolved'] or data['mode']!=kind or (kind=='sets' and data['boxes_ok']!=24037):sys.exit(kind+' incomplete')
        if mode=='thm2':step(H,'code/reverse_incl.py','logs/reverse.txt','24037 boxes; 13134 with a successor; 7174 box parts with successor and possible predecessor; outside int R: 0 ;')
    elif mode=='isolation':
        for suffix,size in [('', '192 64'),('_ext','384 32')]:
            cmd='../code/grid'+suffix+'.py 4 3 '
            stem='logs/new_'+('ext_' if suffix else '')
            step('isolation_long/replay',cmd+'cover',stem+'cover.txt','bmin')
            step('isolation_long/replay',cmd+'c2 '+size,stem+'c2.txt','min [')
            import numpy as np
            name='ext_core' if suffix else 'core'
            with np.load(root/'isolation_long/replay/logs'/(name+'.npz')) as z:
                bits=np.unpackbits(z['bits'],axis=1).reshape(-1,int(z['n']),int(z['n']))
                N,M=map(int,size.split())
                assert bits.shape==(M,N,N)
                a,b,c=np.nonzero(bits)
                assert len(set(a))==M
                print('computed margins',b.min(),c.min(),N-1-b.max(),N-1-c.max())
                expected=[85,32,141,12] if suffix else [19,7,41,7]
                assert [b.min(),c.min(),N-1-b.max(),N-1-c.max()]==expected
                if bits[:,[0,-1],:].any() or bits[:,:,[0,-1]].any():sys.exit('boundary not excluded')
        step('isolation_long/replay','../contact_check_angle.py','logs/angle.txt','PASS')
        lines=(root/'isolation_long/replay/logs/angle.txt').read_text().splitlines()
        for row,count in zip(lines,[2059,2061],strict=False):
            assert int(row.split()[1])==count
            l,h=ast.literal_eval(row.split(' in ')[1].split(' pi')[0])
            assert .0707<l<h<.4122
        assert len(lines)==3 and lines[-1]=='PASS'
    elif mode=='archived':
        for name in ('strictCD','strictCD_0685'):
            check_slabs(root/R/'logs'/(name+'.txt'))
        d=root/'checks/reimpl_isolation/logs'
        assert (d/'ACD.txt').read_text().splitlines()[-1].startswith('ACD PASS')
        for i in range(8):
            rows=(d/f'B{i}.txt').read_text().splitlines()
            assert rows[-2].startswith('B PASS') and rows[-1].startswith(f'B {i} min ')
            assert float(rows[-1].split()[3])>0
        print('ACD and eight B logs PASS')
    elif mode=='AB':
        step(R,'strictAB.py A1,A2,B 4','logs/AB.txt')
        if (root/R/'logs/AB.txt').read_text(encoding='utf-8').count('unresolved 0 ')!=3:sys.exit('AB incomplete')
    elif mode=='E':
        step(R,'strictE.py 16','logs/E.txt','E result PASS')
    elif mode.startswith('CD'):
        step(R,'strictCD'+('_0685' if mode=='CD0685' else '')+'.py 33 13 1','logs/strictCD'+('_0685' if mode=='CD0685' else '')+'.txt','slabs 33 unresolved slabs 0 ')
        check_slabs(root/R/'logs'/('strictCD_0685.txt' if mode=='CD0685' else 'strictCD.txt'))
    else:
        for f in ('build','graph','check'):
            step('checks/reimpl_horseshoe','code/'+f+'.py','logs/'+f+'.txt','injectivity' if f=='check' else None)
with tempfile.TemporaryDirectory(dir=root) as cache:
    os.environ.update(NUMBA_CACHE_DIR=cache,TEMP=cache,TMP=cache,TMPDIR=cache)
    main()
