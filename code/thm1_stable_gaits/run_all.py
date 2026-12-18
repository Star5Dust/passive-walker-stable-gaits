"""Rebuilds every file from scratch; stops at the first failure. Usage: python -B run_all.py"""
import hashlib,os,shutil,subprocess,sys,tempfile,time
from pathlib import Path
root=Path(__file__).resolve().parent;os.chdir(root)
for f in Path('logs').glob('*'):
    if f.is_file():f.unlink()
cache=tempfile.mkdtemp();env=dict(os.environ,NUMBA_CACHE_DIR=cache,PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
import numpy,numba,scipy,flint
head=[f'python {sys.version.split()[0]} numpy {numpy.__version__} numba {numba.__version__} scipy {scipy.__version__} python-flint {flint.__version__}']
head+=[hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name for p in sorted(Path('code').glob('*.py'))]
Path('logs/versions.txt').write_text('\n'.join(head)+'\n',encoding='utf-8');print('\n'.join(head))
try:
    for s in (['build.py'],['d4.py','64','9'],['d5.py'],['pair.py'],['strip.py']):
        t=time.time();q=subprocess.run([sys.executable,'-B','code/'+s[0],*s[1:]],env=env,capture_output=True,text=True,encoding='utf-8')
        Path('logs/'+s[0][:-3]+'.txt').write_text(q.stdout+q.stderr,encoding='utf-8')
        print(s[0],'ok' if q.returncode==0 else 'FAILED',round(time.time()-t,1),'s',flush=True)
        if q.returncode:print(q.stderr[-1500:]);sys.exit(1)
finally:shutil.rmtree(cache,ignore_errors=True)
print('ALL CHECKS PASSED')
