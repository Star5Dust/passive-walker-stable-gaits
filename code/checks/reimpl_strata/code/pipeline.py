from levels import *
from audit import negative,compare,optional
from seek import search
import shutil
from pathlib import Path
def encode(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False)
class Context:
    def __init__(self,worker):
        self.w=worker
        self.smoke=worker.mode.startswith('smoke')
        self.out=worker.out
        self.folder=self.out/'state'
        self.folder.mkdir(exist_ok=True)
        self.prefix=''
    def tag(self,key):return self.prefix+('L' if key=='L' else 'A')
    def path(self,key):return self.folder/(key+'.json')
    def exists(self,key):return self.path(key).exists()
    def load(self,key):return json.loads(self.path(key).read_text(encoding='utf8'))
    def begin(self,tag,label,est):
        self.w.batch(tag,label,est)
        return self.w.total
    def commit(self,key,obj,start=None,paid=0):
        if self.exists(key):return
        # Parent validates elapsed CPU before authorizing publication.
        tmp=self.folder/'pending'
        tmp.write_text(encode(obj),encoding='utf8')
        self.w.batch('publish',key,.1)
        if start is not None:
            obj['cpu']=self.w.total-start+paid
            tmp.write_text(encode(obj),encoding='utf8')
        tmp.replace(self.path(key))
        if key.startswith('node') and key!='nodeL' and obj['status']!='split':
            with (self.out/'determinant.jsonl').open('a',encoding='utf8') as f:print(encode(obj),file=f)
    def nodes(self):
        return sorted([self.load(p.stem) for p in self.folder.glob('node[0-9]*.json')],key=lambda v:nominal(v['key']))
    def get(self,k):return self.load(k) if self.exists(k) else {}
def ordinary(c):
    w=c.w
    if c.exists('ordinary'):return
    if c.exists('projection'):w.V=c.load('projection')['V']
    try:
        L=solve(c,'L')
        if L['status']!='done':raise Depth('L')
        trials=['1'] if c.smoke else ['1','24','48']
        for key in trials:
            if c.exists('trial'+key):continue
            c.begin('A','trial '+key,1)
            if not c.exists('start'+key):
                c.commit('start'+key,dict(seconds=w.used.get('A',0)))
            nodes=tree(c,key)
            w.batch('publish','trialCPU',.1)
            cpu=max(w.used.get('A',0)-c.load('start'+key)['seconds'],sum(v['cpu'] for v in nodes))
            c.commit('trial'+key,dict(seconds=cpu))
        if c.smoke and w.mode=='smoke1':return 'pause'
        if not c.smoke:
            if not c.exists('projection'):
                w.batch('publish','estimate',.1)
                times=[c.load('trial'+k)['seconds'] for k in trials]
                compile_seconds=0.
                for line in (w.root/'cpu.txt').read_text().splitlines():
                    _,tag,event,p,q,_=line.split()
                    if tag=='S1compile':
                        if event=='exit':break
                        compile_seconds+=float(p)+float(q)
                w.V=max(720,1.2*(compile_seconds+w.used['L']+min(times))+120)
                leftA=4500-w.used['A']
                leftAll=6840-w.V-w.total
                estimate=15*sum(times)
                c.commit('projection',dict(times=times,compile=compile_seconds,L=w.used['L'],V=w.V,estimate=estimate,worst=45*max(times),
                         leftA=leftA,leftAll=leftAll,shortfall=max(0,-leftAll),stop=estimate>min(leftA,leftAll)))
            if c.load('projection')['stop']:raise Stop('projected time over budget')
            for i in range(1,49):
                if str(i) not in trials:tree(c,str(i))
            cover(c.nodes())
        c.commit('Aok',dict(ok=True))
        reason='main computation finished'
    except Depth as e:
        reason='depth exhausted '+str(e)
        try:search(c,str(e))
        except w.Budget as b:reason+=' '+str(b)
    except (Stop,w.Budget) as e:reason=str(e)
    c.commit('ordinary',dict(reason=reason))
def perform(w):
    c=Context(w)
    assert (w.root/'out/first.ok').read_text()=='8/8 '+w.stamp,'stage 1 missing or made by other programs'
    if w.mode=='part':
        # Proposition L and slice 48 only. A later run of mode main continues from here.
        solve(c,'L')
        tree(c,'48')
        return
    if w.mode=='arb':
        # Inconclusive ball-arithmetic runs on whole cells, see README.
        assert c.exists('Aok') and c.exists('cleanDone'),'run mode main first'
        try:optional(c,c.nodes(),c.get('nodeL'))
        except (Stop,w.Budget) as e:c.commit('endarb',dict(reason=str(e)))
        return
    if c.exists('end') or c.exists('candidate'):return
    if ordinary(c)=='pause':return 'pause'
    if c.exists('candidate'):return
    nodes=c.nodes()
    L=c.get('nodeL')
    try:
        if not c.exists('negative'):
            t=c.begin('controls','negative',3)
            c.commit('negative',negative(c,nodes,w.hashes,w.verify),t)
        trials=[(c.load('trial'+k)['seconds'],int(k)) for k in ('1','24','48') if c.exists('trial'+k)]
        if not trials:
            # Only a partial trial tree may be available after a budget stop.
            trials=[(v['cpu'],int(v['key'].rstrip('LR'))) for v in nodes if v['status']=='done']
        needL=L.get('status')=='done'
        if (needL or trials) and not c.exists('cleanDone'):
            if w.base.name=='code':
                clean=w.root/('smokeClean' if c.smoke else 'clean')
                if not clean.exists():clean.mkdir()
                for p in w.base.glob('*.py'):
                    if not (clean/p.name).exists():shutil.copy2(p,clean/p.name)
                    assert (clean/p.name).read_bytes()==p.read_bytes()
                if c.smoke:
                    shutil.copytree(w.base/'__pycache__',clean/'__pycache__',dirs_exist_ok=True)
                return 'restart'
            if not c.smoke and not c.exists('compiled'):
                w.compile_all('cleancompile')
                c.commit('compiled',dict(ok=True))
            c.prefix='clean'
            if needL and not c.exists('replayL'):
                compare(L,solve(c,'L'))
                c.commit('replayL',dict(ok=True,n=L['n']))
            if trials and not c.exists('replayA'):
                k=str(min(trials)[1])
                repeated=tree(c,k)
                for v in repeated:compare(c.load('node'+v['key']),v)
                c.commit('replayA',dict(ok=True,key=k,count=len(repeated)))
            c.prefix=''
            c.commit('cleanDone',dict(ok=True))
        reason='all items of this run finished'
    except (Stop,w.Budget) as e:reason=str(e)
    c.commit('end',dict(reason=reason))
