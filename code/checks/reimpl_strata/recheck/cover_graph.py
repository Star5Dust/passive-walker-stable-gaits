"""Cover of J, completeness of all levels, edges, cyclic cells, deletion of components and the sets H1, H2, H3."""
from common import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
t0=time.process_time();rng=np.random.default_rng(407)
# ---- cover
keys=[p.stem[4:] for p in ST.glob('node[0-9]*.json')]
nodes={k:load('node'+k) for k in keys}
print('slices',len(keys),'status',{v['status'] for v in nodes.values()},'bisected',[k for k in keys if not k.isdigit()])
leaf=[]
for k,v in nodes.items():
    a,b=Q(int(k)-25,24),Q(int(k)-24,24)
    assert [str(a),str(b)]==v['nominal']
    z,w=[Q(float.fromhex(h)) for h in v['zhex']]
    assert z-w<=a<b<=z+w,k
    ga=[max(Jlo,gam(a)),min(Jhi,gam(b))];assert ga==[Q(x) for x in v['gamma']]
    leaf.append((a,b,k,float(a-z+w),float(z+w-b),v['levels'][-1]['n']))
leaf.sort()
assert leaf[0][0]==-1 and leaf[-1][1]==1 and all(p[1]==q[0] for p,q in zip(leaf,leaf[1:]))
assert gam(Q(-1))<=Jlo and gam(Q(1))>=Jhi
print('slices meet and cover [-1,1]; least excess of a box over its slice',min(min(x[3:5]) for x in leaf),'gamma(-1)=',float(gam(Q(-1))),'gamma(1)=',float(gam(Q(1))),'last n',{x[5] for x in leaf})
L=load('nodeL');z,w=[Q(float.fromhex(h)) for h in L['zhex']]
assert gam(z-w)<Jlo<gam(z+w);print('the box of gamma_- contains 0.0165 strictly: ',float(Jlo-gam(z-w)),float(gam(z+w)-Jlo))
grids={n:grid(n) for n in (32,64,128,256)};print('cells n=32..256: every index covers its nominal cell')
# ---- graphs
tot=dict(level=0,rows=0,none=0,cand=0,rej=0,prog=0,amb=0,frac=0);minrej=9;maxerr=0;diff=[]
for key in [x[2] for x in leaf]+['L']:
    ns=[]
    for n,I,R,init,parts,S in cells(key):
        st=S['stats'];ns.append(n);G=grids[n]
        assert len(R)==len(I)==st['N'] and len(set(map(tuple,I.tolist())))==len(I),(key,n,len(R),len(I))
        assert I.min()>=0 and I.max()<n
        none=sum(r is None for r in R);merged=sum(r is not None and r[2] not in (2,3) for r in R)
        assert none==0 and merged==0 and init==0 and st['failed']==0 and st['fallback']==0
        assert {r[2] for r in R}=={3 if n<=64 else 2}
        O=np.array([r[0] for r in R]);B=np.array([r[1] for r in R])
        assert np.isfinite(O).all() and np.isfinite(B).all() and O[:,6:8].min()>=0 and abs(O[:,14:]).max()<=10
        assert (O[:,14:18]==B[:,:2].reshape(-1,4)).all() and (B[:,:,0]<=B[:,:,1]).all() and (O[:,12]<=O[:,13]).all()
        s,d,rej,prog,gap,err=edges(n,I,O,G)
        maxerr=max(maxerr,err.max());amb=(~rej)&(gap>-err).any(0)
        # dropped edges: 40 random ones and the 5 with the least margin, checked with Fraction
        rr=np.flatnonzero(rej);best=gap[:,rr].max(0);pick=set(rr[np.argsort(best)[:5]])|set(rng.choice(rr,min(40,len(rr)),False))
        for t in pick:
            assert exact(O,I,s[t],d[t],G,int(np.argmax(gap[:,t])));tot['frac']+=1
        minrej=min(minrej,gap[:,prog].max(0).min())
        assert not (prog&~rej).any()      # every edge dropped by the program is certain
        if int((~prog).sum())!=st['edges']:diff.append((key,n,int((~prog).sum()),st['edges']))
        e=~rej;comp,cyc=tarjan(len(I),s[e],d[e])
        nc,lab=connected_components(csr_matrix((np.ones(e.sum()),(s[e],d[e])),shape=(len(I),)*2),connection='strong')
        assert nc==comp.max()+1
        assert len(set(zip(lab,comp)))==nc
        _,cycR=tarjan(len(I),s,d)
        keep=np.zeros(len(I),bool);pos={tuple(c):t for t,c in enumerate(I.tolist())}
        K=[pos[tuple(c)] for c in S['I']];assert len(K)==len(set(K));keep[K]=True
        gapB=min(I[cyc].min(),n-1-I[cyc].max());info=''
        if key!='L':
            assert not (cyc&~keep).any(),(key,n,'cyclic cell lost')
            assert keep.sum()==st['cyclic']==cyc.sum()
            info=f'kept in excess {int((keep&~cyc).sum())}'
        else:
            # certainly inside: r+ + 1e-10 < r*, or upper u + 1e-10 < -e, in Fraction with the widened binary64 cells
            (cx,_,wx),(cr,_,wr)=G;sure=np.zeros(len(I),bool);maybe=np.ones(len(I),bool);mar=np.zeros(len(I))
            for t in np.flatnonzero(cyc|keep):
                c=Q(float(cr[I[t,1]]));lo,hi=c-Q(wr),c+Q(wr);u0,u1=Q(float(O[t,12])),Q(float(O[t,13]))
                sure[t]=hi+PAD<RS or u1+PAD<-EE;maybe[t]=lo-PAD<RS or u0-PAD<=EE;mar[t]=float(max(RS-hi,-EE-u1))
            bad=set(comp[cyc&~sure]);gone=cyc&np.array([c not in bad for c in comp])
            mine=cyc&~gone
            assert not (mine&~keep).any()
            assert gapB>=1
            # cells deleted by the program and cyclic here must lie in components that are certainly inside as a whole
            pg=cyc&~keep;assert not (pg&~gone).any() and sure[gone].all()
            E=[(int(p),int(q)) for p,q in zip(s[e],d[e])]
            def H3(F):
                H=[F&maybe]
                for _ in range(2):
                    x=np.zeros(len(I),bool)
                    for p,q in E:
                        if H[-1][p] and H[-1][q]:x[p]=True
                    H.append(x)
                return [int(h.sum()) for h in H]
            ncyc=len(set(comp[cyc]));info=f'components {ncyc} deleted {len(set(comp[gone]))} deleted cells {int(gone.sum())} least margin {mar[gone].min() if gone.any() else None} remaining {int(mine.sum())} H={H3(mine)} with the family of the program H={H3(keep)} recorded H={st["H"]} remaining {st["remaining"]}'
        for q,v in zip(('level','rows','none','cand','rej','prog','amb'),(1,len(I),none,len(s),int(rej.sum()),int(prog.sum()),int(amb.sum()))):tot[q]+=v
        if key in ('1','24','48','L') or n==256 and cyc.sum()!=keep.sum():
            print(key,n,'cells',len(I),'parts',parts,'candidates',len(s),'dropped',int(rej.sum()),'cyclic here',int(cyc.sum()),'recorded',st['cyclic'],'rectangles only',int(cycR.sum()),'gap',int(gapB),info)
    assert ns==([64,128,256] if key=='L' else [32,64,128,256]),(key,ns)
print('total',tot);print('least L-R of the edges dropped by the program (1e-12)',minrej,'largest rounding bound',maxerr,'levels with a different number of edges',diff)
print('PASS CPU',time.process_time()-t0)
