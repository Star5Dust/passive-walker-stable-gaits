"""Run next to maps.py, with assertions enabled."""
import sys,time
start=time.perf_counter()
import numpy as np
from flint import arb as A, arb_mat as Mat, ctx
import maps as m
ctx.prec=100
if not __debug__: sys.exit('enable assertions')
I=Mat([[1,0],[0,1]])
Z=[(A(g).root(3)-A('1.065'))/A('.095') for g in ('2/9','11/12')]
centers=[[('.2532405919804675','.044313422035952295'),('.24562770499078762','.09702651585030055')],
         [('.25135629','.04125944'),('.25792274','.034996009'),('.24362133','.050959986'),('.2428042','.10186652')]]
def vec(v): return Mat([[A(x)] for x in v])
def lower(a): return float(a.lower()) # display only
def small(v): return max(float(abs(x).upper()) for x in v)
def regular(M):
    a,b,c,d=M.entries()
    return a*d-b*c
def solve(M,y):
    a,b,c,d=M.entries()
    t=a*d-b*c
    assert not t.contains(0)
    return Mat([[d,-b],[-c,a]])*y*(1/t)
def enc(x,z,w,D=2,optional=False):
    p=[float(a.mid()) for a in [*x,z]]
    widths=[float(abs(a-b).upper())*1.000001+1e-15 for a,b in zip([*x,z],p)]
    for j in range(2): widths[j]+=w
    assert all(abs(a-v)+(A(w) if j<2 else 0)<A(h) for j,(a,v,h) in enumerate(zip([*x,z],p,widths)))
    o,k=m.Pbox(p,widths,False,D)
    if k and optional:return None
    assert k==0 and np.isfinite(o).all() and (o[:,1]>=0).all(),(k,p,widths)
    b=[[A(float(a),float(r)) for a,r in zip(y[0,:3],y[1,:3])] for y in o]
    return vec([row[0] for row in b]),Mat([row[1:] for row in b])
def fixed(x,z,w):
    y,D=enc(x,z,w)
    r=enc(x,z,0)[0]-x
    delta=solve(I-D,r)
    assert all(abs(a)<w for a in delta),delta
    return x+delta,D
def curve():
    n=320
    grid=[Z[0]+(Z[1]-Z[0])*i/n for i in range(n+1)]
    x=vec(centers[0][0])
    margins=[1.]*3
    for i,(l,h) in enumerate(zip(grid,grid[1:])):
        z=l.union(h)
        for k in range(3):
            y,D=enc(x,z.mid(),0)
            x=vec([a.mid() for a in x+solve(I-D,y-x)])
        w=5e-5
        v,D=fixed(x,z,w)
        gap=[w-abs(a) for a in v-x]
        dist=[a-A(b)-w for a,b in zip(x,['.19','.016'])]+[A(b)-a-w for a,b in zip(x,['.32','.109'])]
        assert all(a>A('.0252') for a in dist)
        left=fixed(x,l,w)[0]
        if i:
            link=[w-abs(a) for a in left-last]
            assert all(a>0 for a in link)
            margins[2]=min(margins[2],*map(lower,link))
        else: ends=[left]
        last=x
        margins[:2]=[min(u,*map(lower,vv)) for u,vv in zip(margins,[gap,dist])]
    ends.append(fixed(x,h,w)[0])
    print('segments',n,'inclusion, R distance, link',margins,flush=True)
    for i,v in enumerate(ends):
        c=vec(centers[i][0])
        assert all(abs(a)<A('7e-6') for a in v-c)
        v,_=fixed(c,Z[i],7.001e-6)
        r=v-c
        print('end',i,'distance <=',small(r))
        assert all(abs(a)<A(['1e-7','1.1e-8'][i]) for a in r)
def local(i,negative):
    z=Z[i]
    X=list(map(vec,centers[i]))
    partner=[[0,1],[0,2,1,3]][i]
    Ds=[]
    for j,x in enumerate(X):
        Y,D=enc(x,z,7.001e-6,3)
        Ds.append(D)
        assert all(abs(a)<A('.00005') for a in Y-X[partner[j]])
        for y in X[:j]: assert any(abs(a)>A('.006') for a in y-x)
        if not i:
            v,_=fixed(x,z,7.001e-6)
            assert all(abs(a)<A('1e-7') for a in v-x)
            if j==0:
                q=[regular(I-D),regular(I+D),1-regular(D)]
                assert all(a>0 for a in q)
                print('Schur lower',list(map(lower,q)))
    bounds=[[(1.7535,1.7665),(-6.1603,-6.0397)],[(-.64,-.56),(1.14,1.26),(1.11,1.29),(-21.4,-20.6)]]
    for j,D in enumerate(Ds):
        v=regular(I-Ds[partner[j]]*D)
        a,b=map(lambda u:A(str(u)),bounds[i][j])
        print(i,j,'det bounds',lower(v),float(v.upper()),flush=True)
        if negative and j==0: assert v<0,'negative control: reversed left index'
        assert a<v<b
def graph(i):
    z=Z[i]
    n=32
    C=[(x,r) for x in range(n) for r in range(n)]
    pairs=None
    total=0
    while n<=2**20:
        W=[A('.065')/n,A('.0465')/n]
        X=[vec([A('.19')+(2*x+1)*W[0],A('.016')+(2*r+1)*W[1]]) for x,r in C]
        # square superset for derivative, narrow rectangular evaluation by MVT
        B=[enc(x,z,float(W[0])*1.00001,optional=True) for x in X]
        Y=[enc(x,z,0)[0] if b else None for x,b in zip(X,B)]
        total+=len(C)
        if pairs is None:
            pairs=((a,b) for a in range(len(C)) for b in range(a+1))
        keep=[]
        for a,b in pairs:
            if B[a] and any(abs(u)>w for u,w in zip(B[a][0]-X[b],W)): continue
            if B[b] and any(abs(u)>w for u,w in zip(B[b][0]-X[a],W)): continue
            if B[a] and B[b]:
                D,E=B[a][1],B[b][1]
                T=I-E*D
                if not regular(T).contains(0):
                    da=solve(T,Y[b]-X[a]+E*(Y[a]-X[b]))
                    if any(abs(u)>w for u,w in zip(da,W)):continue
                    db=Y[a]-X[b]+D*da
                    if any(abs(u)>w for u,w in zip(db,W)):continue
            keep.append((a,b))
        ids=sorted(set(k for pair in keep for k in pair))
        assert ids
        print('end grid',i,n,len(C),'failed',B.count(None),'kept',len(ids),'pairs',len(keep),flush=True)
        gaps=[]
        for k in ids:
            for c in centers[i]:
                g=[A('7e-6')-abs(u)-w for u,w in zip(X[k]-vec(c),W)]
                if all(t>0 for t in g):
                    gaps.extend(g)
                    break
            else:break
        else:
            print('localized',total,'margin',min(map(lower,gaps)),flush=True)
            return
        index={a:j*4 for j,a in enumerate(ids)}
        C=[(2*C[k][0]+p,2*C[k][1]+q) for k in ids for p in range(2) for q in range(2)]
        pairs=[(index[a]+p,index[b]+q) for a,b in keep for p in range(4) for q in range(4)]
        n*=2
    raise ArithmeticError('unresolved')
if __name__=='__main__':
    local(0,'--negative' in sys.argv)
    local(1,False)
    curve()
    for i in range(2): graph(i)
    print('PASS seconds',time.perf_counter()-start)

