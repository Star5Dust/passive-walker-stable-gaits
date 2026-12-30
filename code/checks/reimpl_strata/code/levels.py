"""Fixed grids, level certificates and acceptance tests."""
from numeric import *
import json,time
def possible(r,rho):
    a,b=widen(r)
    l,h=widen(rho)
    flags=a<=.05,b>=.05 and l<=.05,b>=.05 and h>=.05
    assert any(flags)
    return flags
def accept(stats,bounds=limits):
    assert not stats['failed'] and not stats['unknown'],'unresolved'
    for name,top,limit in zip(classes,stats['top'],bounds):
        if top:assert Q(top[0]['U'])<=limit,'class '+name+' over limit'
def rank(v):
    return (-v['U'],nominal(v['key'])[0],*v['ij'])
def describe(n,i,j,key,D):
    return dict(key=key,n=n,ij=[int(i),int(j)],center=center(n,i,j),width=grid(n)[2],jet=D)
def summarize(n,I,key,initial,data,stats):
    w=grid(n)[2]
    rows=[project(x,w) for x in data]
    O=np.array([r for r,_ in rows]).reshape(-1,18)
    F=data.count(None)
    stats.update(n=n,N=len(I),initial=initial,failed=F,fallback=sum(int(f) for _,f in rows),
                 merged=sum(d is not None and d[2]=='4x3' for d in data))
    if n>=128 and F*100>len(I):raise Stop('failure rate')
    s,d=graph(n,I,O)
    ok,l=cd.scc(len(I),s,d)
    gap=int(min(I[ok].min(),n-1-I[ok].max())) if ok.any() else 'empty'
    stats.update(cyclic=int(ok.sum()),gap=gap,components=len(set(l[ok])),edges=len(s))
    targets=[]
    if key=='L':
        margins=np.full(len(I),-np.inf)
        maybe=np.ones(len(I),bool)
        for t in np.flatnonzero(ok):
            if data[t] is None:continue
            a,b=widen(box(center(n,*I[t])[1],w[1]))
            u,v=widen(O[t,12:14])
            margins[t]=max(down(.05-b),down(-.00032-v))
            maybe[t]=a<.05 or u<=.00032
        keep=prune(ok,l,margins>0)
        gone=ok&~keep
        H=paths(keep&maybe,s,d)
        stats.update(deleted_components=len(set(l[gone])),deleted=int(gone.sum()),
                     margin=float(margins[gone].min()) if gone.any() else 'empty',
                     H=[int(x.sum()) for x in H],remaining=int(keep.sum()))
        targets=np.flatnonzero(H[2]).tolist()
        stats['pass']=not targets and not F and gap!=0
    else:
        keep=ok
        top=[[],[],[]]
        counts=[0]*3
        unknown=0
        for t in np.flatnonzero(ok):
            if data[t] is None:
                counts=[v+1 for v in counts]
                targets.append(int(t))
                continue
            _,B,D=data[t]
            i,j=I[t]
            x,r=map(lambda a:box(*a),zip(center(n,i,j),w))
            E=det(x,r,box(*slab(key)),B)
            flags=possible(r,B[1])
            unknown+=int(E is None)
            bad=E is None
            for h,yes in enumerate(flags):
                if not yes:continue
                counts[h]+=1
                if E:
                    U=E[1]
                    assert math.isfinite(U)
                    top[h].append(dict(U=U,**describe(n,i,j,key,D)))
                    bad|=Q(U)>limits[h]
            if bad:targets.append(int(t))
        top=[sorted(q,key=rank)[:100] for q in top]
        stats.update(top=top,counts=counts,unknown=unknown,unresolved=len(targets),
                     maxima=[v[0] if v else 'empty' for v in top],infinite=F)
        stats['pass']=not targets
        if not targets:accept(stats)
    payload=dict(I=I[keep].tolist())
    if key=='L' and stats['pass']:
        payload['family']=[describe(n,*I[t],key,data[t][2]) for t in np.flatnonzero(keep)]
    if targets and n==(4096 if key=='L' else 1024):
        mask=keep[s]&keep[d]
        payload.update(allI=I.tolist(),targets=targets,s=s[mask].tolist(),d=d[mask].tolist())
    return payload

def level(ctx,key,n,I):
    tag=ctx.tag(key)
    path=ctx.prefix+f'{key}-{n}'
    if ctx.exists(path):return ctx.load(path)
    if len(I)>60000:raise Stop(f'{key} n={n} N={len(I)}>60000')
    z=slab(key)
    ctx.begin(tag,path+' grid',3)
    grid(n)
    data=[]
    initial=0
    paid=0
    slow=.05
    pos=0
    while pos<len(I):
        part=path+f'-part{pos}'
        if ctx.exists(part):
            rec=ctx.load(part)
            chunk=[None if v is None else (np.asarray(v[0]),tuple(map(tuple,v[1])),v[2]) for v in rec['rows']]
        else:
            count=min(len(I)-pos,512,int(35/slow) or 1)
            before=ctx.begin(tag,part,1+count*slow)
            chunk=[]
            fail=0
            for i,j in I[pos:pos+count]:
                tick=time.process_time()
                v,f=resolve(n,int(i),int(j),z)
                slow=max(slow,time.process_time()-tick)
                chunk.append(v)
                fail+=f
            rec=dict(initial=fail,slow=slow,rows=[None if v is None else (v[0].tolist(),v[1],v[2]) for v in chunk])
            ctx.commit(part,rec,before)
        slow=max(slow,rec['slow'])
        paid+=rec['cpu']
        initial+=rec['initial']
        data.extend(chunk)
        pos+=len(chunk)
    start=ctx.begin(tag,path+' graph',min(55,2+len(I)*.00075))
    stats={}
    try:payload=summarize(n,I,key,initial,data,stats)
    except Stop as e:
        payload={}
        stats['stop']=str(e)
    obj=dict(stats=stats,**payload)
    ctx.commit(path,obj,start,paid)
    return obj

def solve(ctx,key,I=None):
    isL=key=='L'
    path=ctx.prefix+'node'+key
    if ctx.exists(path):return ctx.load(path)
    z=slab(key)
    node=dict(key=key,zhex=[t.hex() for t in z],levels=[],cpu=0)
    if not isL:
        a,b=nominal(key)
        node.update(nominal=[str(a),str(b)],gamma=[str(max(Jlo,gamma(a))),str(min(Jhi,gamma(b)))])
        if gamma(a)>Jhi or gamma(b)<Jlo:
            node.update(gamma=[],excluded=str(gamma(a))+' > .028' if gamma(a)>Jhi else str(gamma(b))+' < .0165',zhex='n/a',status='outside J')
            ctx.commit(path,node)
            return node
    if ctx.smoke:
        n=512
        I=np.array(list(itertools.product(range(232,250),range(125,146))),dtype=np.int64)
    elif I is None:
        n=64 if isL else 32
        I=full(n)
    else:n=512
    while True:
        obj=level(ctx,key,n,I)
        v=obj['stats']
        v['cpu']=obj['cpu']
        node['cpu']+=obj['cpu']
        if not isL and 'maxima' in v:
            v['increases']=[]
            if node['levels']:
                for h,(old,new) in enumerate(zip(node['levels'][-1]['maxima'],v['maxima'])):
                    if old!='empty' and new!='empty' and new['U']>old['U']:v['increases'].append([classes[h],new['ij']])
        node['levels'].append({k:w for k,w in v.items() if k!='top'})
        if isL and n==64 and (v.get('gap')==0 or v.get('stop','').startswith('F*N')):
            node['levels'][-1]['discarded']=True
            n=128
            I=full(n)
            continue
        if 'stop' in v or (isL and v['gap']==0):
            raise Stop(f"{key} {n} "+v.get('stop','L2 gap=0'))
        if v['pass']:
            node.update(status='done',n=n)
            if isL:node.update(family=obj['family'])
            else:node.update(top=v['top'],maxima=v['maxima'],counts=v['counts'])
            break
        if n==(4096 if isL else 1024) or ctx.smoke:
            node.update(status='split' if not isL and len(key)-len(key.rstrip('LR'))<2 and not ctx.smoke else 'unresolved',n=n)
            break
        n*=2
        I=cd.sub(np.asarray(obj['I'],dtype=np.int64).reshape(-1,2))
    ctx.commit(path,node)
    return node
def tree(ctx,key,I=None):
    node=solve(ctx,key,I)
    if node['status']=='split':
        parent=np.asarray(ctx.load(ctx.prefix+key+'-512')['I'],dtype=np.int64).reshape(-1,2)
        return [node]+tree(ctx,key+'L',parent)+tree(ctx,key+'R',parent)
    if node['status']=='unresolved':raise Depth(key)
    return [node]
class Depth(Stop):pass
def cover(nodes):
    leaves=sorted((v for v in nodes if v['status']!='split'),key=lambda v:nominal(v['key']))
    end=Q(-1)
    for v in leaves:
        a,b=nominal(v['key'])
        assert a==end and v['status'] in ('done','outside J')
        end=b
        if v['status']=='done':
            k=v['key']
            while True:
                slab(k)
                if k[-1] not in 'LR':break
                k=k[:-1]
        else:assert gamma(a)>Jhi or gamma(b)<Jlo
    assert end==1
def combined(nodes):
    return [sorted([cell for v in nodes if v['status']=='done' for cell in v['top'][h]],key=rank)[:100] for h in range(3)]
