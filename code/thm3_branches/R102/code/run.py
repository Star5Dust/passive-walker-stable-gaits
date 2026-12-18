import argparse, time, multiprocessing as mp, sys
from plan import (arguments,groups,folder,save,read,boxfile,children,write,ROOT)
def init(total,lock,limit,path):
    global shared,mutex,cap,base,ledger,used
    shared,mutex,cap,base,ledger,used=total,lock,limit,0,path,0.
def book(reserve):
    global base,used
    with mutex:
        now=time.process_time()
        shared.value+=now-base-used
        base=now
        used=reserve if shared.value+reserve<=cap else 0
        shared.value+=used
        write(ledger,dict(charged=shared.value))
        return used>0
class BudgetStop(Exception):pass
def checkpoint():
    if time.process_time()-base>20 and not book(25):
        raise BudgetStop()
def segment(task):
    path,rows=task
    cache=None
    good=bad=0
    queue=list(reversed(rows))
    try:
        while queue:
            l,h,term=queue.pop()
            file=boxfile(path,l,h)
            if file.exists():
                old=read(file)
                if (old['lo'],old['hi'],old['terminal'])!=(l,h,term):raise ValueError(file)
                if old['ok']:continue
                if children(l,h,term):
                    queue.extend(reversed(children(l,h,term)))
                    continue
            if not book(25):return good,bad,True
            import proof
            proof.checkpoint=checkpoint
            start=time.process_time()
            try:
                data,w,Q,center=proof.prepare(l,h,cache if not term else None,1.1 if term else 3)
                fresh=Q is not cache
                cache=Q
                o=proof.trial(data,w,Q,l,h,term)
                o.update(ok=True,center= center,fresh=fresh)
                good+=1
            except BudgetStop:
                return good,bad,True
            except Exception as exc:
                cache=None
                o=dict(lo=l,hi=h,ok=False,error=repr(exc))
                sub=children(l,h,term)
                if sub:queue.extend(reversed(sub))
                else:bad+=1
                print('split' if sub else 'FAILED',l,h,repr(exc),flush=True)
            o.update(terminal=term,cpu=time.process_time()-start)
            save(file,o)
    finally:
        book(0)
    return good,bad,False
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--hours',type=float,default=15.)
    args=arguments(parser)
    if not (1<=args.workers<=10 and 0<args.hours<=15):parser.error('workers 1..10, hours (0,15]')
    path=folder(args.a0,args.pilot)
    path.mkdir(exist_ok=True,parents=True)
    jobs=[]
    for name,rows in groups(args.a0,args.pilot).items():
        sub=path/name
        sub.mkdir(exist_ok=True)
        for i in range(0,len(rows),20):
            jobs.append((sub,rows[i:i+20]))
    n=min(args.workers,len(jobs))
    ledger=path/'cpu.json'
    import json
    prev=json.loads(ledger.read_text())['charged'] if ledger.exists() else 0
    limit=3600*args.hours
    if prev+25+2*n+5>=limit:
        print('budget stop',prev);return
    total=mp.Value('d',prev)
    lock=mp.Lock()
    start=time.perf_counter()
    parent=0
    paused=False;bad=good=0
    with mp.Pool(n,init,(total,lock,limit-2*n-5,ledger)) as pool:
        for x,y,z in pool.imap_unordered(segment,jobs,chunksize=1):
            good+=x;bad+=y;paused|=z
            with lock:
                now=time.process_time()
                total.value+=now-parent
                parent=now
                write(ledger,dict(charged=total.value))
        pool.close();pool.join()
    total.value+=time.process_time()-parent+0.2*n
    write(ledger,dict(charged=total.value))
    print('budget stop' if paused else 'queue complete','new',good,'failed leaves',bad,'charged',total.value,'wall',time.perf_counter()-start)
    if bad:sys.exit(1)
if __name__=='__main__':main()

