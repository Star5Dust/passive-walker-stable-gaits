import sys,os,time,ctypes as ct,subprocess as sp,queue,threading,json,hashlib,shutil
from pathlib import Path
from collections import defaultdict
if not __debug__: sys.exit("assertions required")
base=Path(__file__).resolve().parent
root=base.parent
os.chdir(base)
for name in 'NUMBA_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS'.split(): os.environ[name]='1'
os.environ['PYTHONUTF8']='1'
os.environ.pop('NUMBA_CACHE_DIR',None)   # the cache stays in __pycache__ next to the programs
mode=sys.argv[1] if len(sys.argv)==2 else ''
if mode not in 'check compile first part main arb smoke1 smoke2'.split():sys.exit('usage: run.py check|compile|first|part|main|arb|smoke1|smoke2')
out=root/('smoke' if mode.startswith('smoke') else 'out')
out.mkdir(exist_ok=True)
ledger=root/'cpu.txt'
# Stored results are reused only by the programs that made them.
programs=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+' '+p.name+'\n' for p in sorted(base.glob('*.py')))
def guard():
    if mode=='check':return
    stampfile=out/'programs.sha256'
    if stampfile.exists():
        if stampfile.read_text()!=programs:
            sys.exit('The programs differ from those that made '+out.name+'. Delete out, smoke, clean, smokeClean and cpu.txt, then start again with compile.')
    elif any(out.iterdir()):
        sys.exit('Results without a program record in '+out.name+'. Delete out, smoke, clean, smokeClean and cpu.txt, then start again with compile.')
    else:
        shutil.rmtree(root/('smokeClean' if mode.startswith('smoke') else 'clean'),ignore_errors=True)
        stampfile.write_text(programs,newline='\n')
    if mode=='compile':shutil.rmtree(base/'__pycache__',ignore_errors=True)
guard()
def cpu(h):
    a,b,c,d=[ct.c_ulonglong() for _ in range(4)]
    if not ct.windll.kernel32.GetProcessTimes(ct.c_void_p(h),*[ct.byref(x) for x in (a,b,c,d)]): raise ct.WinError()
    return c.value+d.value
def append(path,s):
    with path.open('a',encoding='utf8') as f: print(s,file=f)
def record(event):
    global pt,ct0,total
    now=cpu(-1)
    child=cpu(int(proc._handle)) if proc else 0
    dp,dc=now-pt,child-ct0
    assert min(dp,dc)>=0
    pt,ct0=now,child
    total+=(dp+dc)
    used[stage]+=(dp+dc)/1e7
    stamp=time.strftime('%Y-%m-%dT%H:%M:%S')
    append(ledger,f'{stamp} {stage} {event} {dp/1e7:.7f} {dc/1e7:.7f} {total/1e7:.7f}')
    if event=='end': append(out/'progress.txt',f'{stamp} {stage} {label} {total/1e7:.7f}s')
    return total/1e7
def watch(folder):
    global proc,ct0,stage,label
    q=queue.Queue()
    start=record('start')
    limit=60
    proc=sp.Popen([sys.executable,'-B','worker.py',mode,str(out)],cwd=folder,stdin=sp.PIPE,stdout=sp.PIPE,
                  text=True,encoding='utf8',creationflags=sp.BELOW_NORMAL_PRIORITY_CLASS)
    def read():
        for line in proc.stdout:q.put(line)
        q.put(None)
    threading.Thread(target=read,daemon=True).start()
    try:
        while True:
            try: line=q.get(timeout=1)
            except queue.Empty:line=''
            now=record('poll' if not line else 'end')
            if now-start>limit or (mode.startswith('smoke') and used['smoke']>59):
                raise RuntimeError('batch timeout '+label)
            if line is None:break
            if not line:continue
            tag,label,est,t,V=json.loads(line)
            if abs(ct0/1e7-t)>=1: raise RuntimeError('child accounting mismatch')
            if tag=='done':break
            if tag!='publish':stage='smoke' if mode.startswith('smoke') else tag
            limit=300 if tag.endswith('compile') else 60
            start=record('start')
            assert 0<est<=limit
            stop=''
            if tag!='publish' and start+est>6840: stop='114min'
            if tag.startswith('S1') and sum(v for k,v in used.items() if k.startswith('S1'))+est>900:stop='S1 15min'
            if tag in ('L','A','seek'):
                if used[tag]+est>{'L':1200,'A':4500,'seek':300}[tag]:stop=tag+' cap'
                if start+est>6840-V:stop='114-V'
            if mode.startswith('smoke') and used['smoke']+est>58:stop='smoke cap'
            proc.stdin.write(json.dumps([start,dict(used),stop])+'\n')
            proc.stdin.flush()
        if proc.wait(timeout=30):raise RuntimeError('worker failed '+label)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
        record('exit')
        proc=None
        ct0=0
used=defaultdict(float)
pt=ct0=total=0
proc=None
if ledger.exists():
    for row in ledger.read_text().splitlines():
        _,k,event,p,c,s=row.split()
        used[k]+=float(p)+float(c)
        total=round(float(s)*1e7)
    if event!='final':sys.exit('incomplete: CPU accounting interrupted')
stage='smoke' if mode.startswith('smoke') else 'S1' if mode in ('check','first','compile') else 'main'
label='boot'
error=''
passed=True
try:
    if record('launch')+5<6840 and (stage!='smoke' or used[stage]<53):
        watch(base)
        if label=='restart' and record('restart')+5<6840:
            stage='smoke' if mode.startswith('smoke') else 'clean'
            label='boot-clean'
            watch(root/('smokeClean' if mode.startswith('smoke') else 'clean'))
    else:error='no startup reserve'
except KeyboardInterrupt:
    error='interrupted '+label
except Exception as e:
    error=str(e)
    raise
finally:
    try:
        if mode in ('main','part','arb','smoke1','smoke2'):
            from report import report
            passed=report(out,record('summary'),error,mode,hashlib.sha256(programs.encode()).hexdigest())
    finally:
        print('CPU s',record('final'),dict(used))
if mode=='main' and not passed:sys.exit('NOT PASSED, see out/summary.txt')
