"""Point diagnostics only. No interval conclusion from Newton."""
from numeric import *
import fl
from checks import pointdet
def evaluate(x,z):
    p=np.empty(8)
    if not (.1<x[0]<.4 and .001<x[1]<.2):raise ValueError()
    if fl.Pf(*x,z,p) or not np.isfinite(p).all():raise ValueError()
    return p
def shoot(seed,z):
    X=np.array(seed,float)
    n=len(X)
    for _ in range(12):
        P=np.array([evaluate(x,z) for x in X])
        F=P[:,:2]-np.roll(X,-1,axis=0)
        error=float(np.max(abs(F)))
        if error<1e-11:
            if np.all((X>=[.19,.016])&(X<=[.32,.109])):return X,P,error
            return
        J=np.roll(-np.eye(n*2),2,axis=1)
        for i,v in enumerate(P):J[2*i:2*i+2,2*i:2*i+2]+=v[[2,3,5,6]].reshape(2,2)
        X-=np.linalg.solve(J,F.ravel()).reshape(n,2)
def routes(adj,t,route,budget):
    if not budget[0]:return
    budget[0]-=1
    for v in adj.get(route[-1],()):
        if v==t:yield route
        elif len(route)<12 and budget[0]:yield from routes(adj,t,route+[v],budget)
def search(ctx,key):
    isL=key=='L'
    n=4096 if isL else 1024
    rec=ctx.load(f'{key}-{n}')
    adj={}
    for a,b in zip(rec['s'],rec['d']):adj.setdefault(a,[]).append(b)
    if not isL:
        a,b=nominal(key)
        l,r=max(Jlo,gamma(a)),min(Jhi,gamma(b))
        gs=[(l+r)/2,l,r]
    else:gs=[Jlo]
    attractors=[]
    for t in rec['targets']:
        i,j=rec['allI'][t]
        for g in gs:
            label=f'points_{key}_{t}_{g.numerator}_{g.denominator}'
            if ctx.exists(label):
                attractors=ctx.load(label)['attractors']
                continue
            tick=ctx.begin('seek',label,5)
            z=fl.zof(float(g))
            probes=[]
            seeds=[]
            if not isL:
                for p,q in itertools.product(range(3),repeat=2):
                    x=(float(Q('.19')+Q('.13')*(2*i+p)/(2*n)),float(Q('.016')+Q('.093')*(2*j+q)/(2*n)))
                    seq=[x]
                    try:
                        v=evaluate(x,z)
                        probes.append([x,pointdet(*x,z,v),v[1]])
                        for _ in range(12):
                            seeds.append(seq)
                            seq=seq+[evaluate(seq[-1],z)[:2]]
                    except ValueError:
                        if len(probes)<3*p+q+1:probes.append([x,None])
            for route in itertools.islice(routes(adj,t,[t],[5000]),128):
                seeds.append([center(n,*rec['allI'][u]) for u in route])
            for seed in seeds:
                try:result=shoot(seed,z)
                except (ValueError,np.linalg.LinAlgError,ZeroDivisionError):continue
                if result is None:continue
                X,P,err=result
                N=len(X)
                reason=''
                if isL:
                    W=[x[1]<.05-1e-6 or fl.tuf(*p[:2],z)[1]<-.00032-1e-6 for x,p in zip(X,P)]
                    if any(all(W[(a+b)%N] for b in range(3)) and np.max(abs(X[a]-X[(a+2)%N]))>1e-6 for a in range(N)):
                        reason='L + external premise' if all(W) else 'L'
                    if all(W) and N<=2:
                        if np.max(abs(X[-1]-X[0]))<1e-6:
                            u,v=fl.tuf(*X[0],z)
                            if abs(u)>.0016 or abs(v)>.00032:reason='external premise p'
                        else:
                            A,B=[p[[2,3,5,6]].reshape(2,2) for p in P]
                            if max(abs(np.linalg.eigvals(A@B)))>=1:reason='external premise O not attracting'
                            elif not any(np.min(np.max(abs(X-y),axis=1))<1e-6 for y in attractors):
                                attractors.append(X[0].tolist())
                                if len(attractors)>1:reason='external premise two orbits O'
                else:
                    c=center(n,i,j)
                    if not np.any(np.all(abs(X-c)<=np.array(grid(n)[1])/2,axis=1)):continue
                    for x,p in zip(X,P):
                        if abs(x[1]-.05)<=1e-6 or (x[1]>.05 and abs(p[1]-.05)<=1e-6):continue
                        h=0 if x[1]<.05 else 1 if p[1]<.05 else 2
                        if abs(pointdet(*x,z,p))>float(limits[h])+1e-6:reason='A '+classes[h]
                if reason:
                    ctx.commit('candidate',dict(reason=reason,gamma=str(g),orbit=X.tolist(),residual=err,attractors=attractors))
                    return
            ctx.commit(label,dict(attractors=attractors,probes=probes,seeds=len(seeds)),tick)
