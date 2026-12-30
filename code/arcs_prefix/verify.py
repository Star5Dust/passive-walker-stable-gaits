"""Run all checks of the prefix bounds and write logs/verify.txt.

Run from the distribution root:   python -B arcs_prefix/verify.py
Steps, one process at a time: cells.py (rebuild the retained cells and compare with the stored list); check.py on the
rebuilt cells; its negative control; recompute.py; its negative control.  If the file orbits.csv is present in this
folder, check.py also makes its optional spot check.  About 15.1 s.  Do not run with -O.
"""
import os,subprocess,sys,time
from pathlib import Path
if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):sys.exit('Enable assertions')
base=Path(__file__).resolve().parent
(base/'logs').mkdir(exist_ok=True)
orbits=['--orbits','orbits.csv'] if (base/'orbits.csv').is_file() else []
steps=[(['cells.py'],0,'CELL SETS IDENTICAL'),
       (['check.py','--cells','logs/cells.npz',*orbits],0,'minimum margin units 1e-9 62200'),
       (['check.py','--cells','logs/cells.npz','--wrong'],1,'FAIL'),
       (['../checks/prefix/recompute.py'],0,'PASS'),
       (['../checks/prefix/recompute.py','--negative'],1,'ArithmeticError: 0 r failed')]
ok=True
with (base/'logs/verify.txt').open('w',encoding='utf-8',newline='\n') as log:
    def say(*a):
        line=' '.join(map(str,a));print(line,flush=True);log.write(line+'\n')
    for args,code,marker in steps:
        t=time.perf_counter()
        say('$ python -B',*args)
        p=subprocess.run([sys.executable,'-B','-u',*args],cwd=base,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        out=p.stdout.decode('utf-8','replace').replace('\r\n','\n')
        if code:  # keep the traceback of a negative control short and free of local paths
            out='\n'.join(r for r in out.splitlines() if not r.lstrip().startswith(('File ','~','^')))+'\n'
        for row in out.rstrip().splitlines():say('  '+row)
        good=p.returncode==code and marker in out
        ok&=good
        say('exit',p.returncode,'expected',code,'OK' if good else 'NOT AS EXPECTED','wall seconds',round(time.perf_counter()-t,2))
    say('ALL STEPS AS EXPECTED' if ok else 'FAILED')
sys.exit(0 if ok else 1)
