from levels import *
import arb2 as ar
from checks import contains
from pathlib import Path
import tempfile
def negative(ctx,nodes,hashes,verify):
    results={}
    for v in nodes:
        if v['status']!='done' or not v['top'][0] or v['top'][0][0]['U']<=.1:continue
        stats=ctx.load(v['key']+'-'+str(v['n']))['stats']
        accept(stats)
        assert stats['counts'][0]>0
        try:accept(stats,(Q('.1'),*limits[1:]))
        except AssertionError as e:assert str(e)=='class 0 over limit'
        else:raise AssertionError('control 1')
        results['limit']=[v['key'],stats['counts'][0],v['top'][0][0]['U'],'class 0 over limit']
        break
    test=json.loads((ctx.out.parent/'out/control.json').read_text())
    for mid,(a,b),values in test:
        assert b-a<.01-2e-8
        for value in values:contains(mid,(a,b),value)
    for mid,(a,b),values in test:
        for value in values:
            try:contains(mid+.01,(a+.01,b+.01),value)
            except AssertionError as e:assert str(e)=="R' outside enclosure"
            else:raise AssertionError('control 2')
    results['shift']=len(test)
    with tempfile.TemporaryDirectory(dir=ctx.out) as folder:
        name='maps.py'
        p=Path(folder)/name
        data=bytearray(Path(name).read_bytes())
        p.write_bytes(data)
        verify(p,hashes[name])
        data[0]^=1
        p.write_bytes(data)
        try:verify(p,hashes[name])
        except AssertionError as e:assert str(e)=='SHA '+name
        else:raise AssertionError('control 3')
    results.update(SHA=True,ok=len(test)>=20 and 'limit' in results)
    return results
def compare(a,b):
    def strip(v):
        if isinstance(v,(list,tuple)):return [strip(x) for x in v]
        if isinstance(v,dict):return {k:strip(x) for k,x in v.items() if k!='cpu'}
        if isinstance(v,float):return v.hex()
        return v
    assert strip((1.0,))==strip([1.0]) and strip([1.0])!=strip([math.nextafter(1.0,2.0)])
    assert strip(a)==strip(b),'clean mismatch '+a['key']
def partition(a,b,k):
    t=[a+(b-a)*i/k for i in range(k+1)]
    assert t[0]==a and t[-1]==b and all(l<r for l,r in zip(t,t[1:]))
    return list(zip(t,t[1:]))
def pieces(v,k):
    n=v['n']
    i,j=v['ij']
    x=Q('.19')+Q('.13')*i/n
    r=Q('.016')+Q('.093')*j/n
    return itertools.product(partition(x,x+Q('.13')/n,k),partition(r,r+Q('.093')/n,k),
                             partition(*nominal(v['key']),1 if k==1 else 8))
def arbound(args):
    x,r,z=[ar.span(*p) for p in args]
    res=ar.run(x,r,z)
    if res is None:return
    X,_,a,b,_=res
    s=ar.A('1.065')+ar.A('.095')*z
    if not (X>0 and 2*s*X<ar.A('1.57')):return
    val=(2*s*X).cos()**2*(x/X)**2*(a-2*r/x*b)
    if val.is_finite():return up(float(abs(val).upper()))
def optional(ctx,nodes,L):
    from strictS1_arb import worker
    slow=5.
    for side in (1,-1):
        for i in range(32):
            key=f'strip_{side}_{i}'
            if not ctx.exists(key):
                tick=ctx.begin('S5',key,min(60,slow*1.4))
                try:ans=worker((i,side))
                except AssertionError as e:
                    ctx.commit('S5',dict(ok=False,at=key,error=str(e)))
                    raise Stop('S5 '+key)
                ctx.commit(key,dict(bounds=ans),tick)
            slow=max(slow,ctx.load(key)['cpu'])
    ctx.commit('S5',dict(ok=True,count=64))
    if not ctx.exists('Aok'):raise Stop('A incomplete')
    speed=max(json.loads((ctx.out.parent/'out/times.json').read_text()))
    unresolved=[]
    tested=0
    for h,top in enumerate(combined(nodes)):
        for idx,v in enumerate(top):
            key=f'crit_{h}_{idx}'
            if not ctx.exists(key):
                for k in (1,2):
                    vals=[]
                    for j,args in enumerate(pieces(v,k)):
                        p=key+f'_{k}_{j}'
                        if not ctx.exists(p):
                            tick=ctx.begin('S4a',p,min(60,1+speed*1.5))
                            ctx.commit(p,dict(U=arbound(args)),tick)
                        data=ctx.load(p)
                        speed=max(speed,data['cpu'])
                        vals.append(data['U'])
                    bound=None if None in vals else max(vals)
                    ok=bound is not None and Q(bound)<=limits[h]
                    if ok:break
                ctx.commit(key,dict(cell=v,U=bound,ok=ok,pieces=len(vals)))
            if not ctx.load(key)['ok']:unresolved.append(key)
            tested+=1
    ctx.commit('S4a',dict(ok=not unresolved,unresolved=unresolved,tested=tested))
    family=L['family']
    if not ctx.exists('arbplan'):
        now=ctx.begin('S4b','estimate',1)
        estimate=max(json.loads((ctx.out.parent/'out/times.json').read_text()))*len(family)
        ctx.commit('arbplan',dict(estimate=estimate,remaining=6840-now))
    plan=ctx.load('arbplan')
    if plan['estimate']>plan['remaining']:raise Stop('S4b estimate '+str(plan))
    n=L['n']
    ids={tuple(v['ij']):k for k,v in enumerate(family)}
    H=[]
    src=[]
    dst=[]
    for t,v in enumerate(family):
        key=f'fam_{t}'
        if not ctx.exists(key):
            tick=ctx.begin('S4b',key,min(60,1+1.5*speed))
            x,r,z=[ar.span(*endpoints(p)) for p in (*zip(v['center'],v['width']),left)]
            ans=ar.run(x,r,z)
            if ans is None:
                ctx.commit('S4b',dict(ok=False,unknown=t))
                return
            def indices(b,o,w):
                q=(b-ar.A(o))*n/ar.A(w)
                lo=int(q.lower().floor().unique_fmpz())-1
                hi=int(q.upper().ceil().unique_fmpz())
                return range(max(0,lo),min(n-1,hi)+1)
            edges=[ids[u] for u in itertools.product(indices(ans[0],'.19','.13'),indices(ans[1],'.016','.093')) if u in ids]
            maybe=not r>=ar.A('.05') or not ans[4]>ar.A('.00032')
            ctx.commit(key,dict(H=maybe,edges=edges),tick)
        rec=ctx.load(key)
        speed=max(speed,rec['cpu'])
        H.append(rec['H'])
        src.extend([t]*len(rec['edges']))
        dst.extend(rec['edges'])
    counts=[int(h.sum()) for h in paths(np.array(H,bool),np.array(src,int),np.array(dst,int))]
    ctx.commit('S4b',dict(ok=counts[-1]==0,H=counts))
