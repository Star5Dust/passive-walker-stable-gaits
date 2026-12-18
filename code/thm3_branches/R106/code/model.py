import sys,os,time,itertools
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.append(str(root/'snapshot/r102_code'))
import plan
from flint import arb as A, arb_series as S,ctx
ctx.prec=128
ctx.threads=1
def need(test,*args):
    if not test:raise ValueError(args)
def pack(x):return list(map(int,x.man_exp()))
def enc(x):return [pack(x.mid()),pack(x.rad())]
def dec(x):return A(tuple(x[0]),tuple(x[1]))
def ball(x):return A(0,abs(x).upper())
lines=(root/'snapshot/p4code/runs/crit4_output.txt').read_text().splitlines()
z0=[A(s.split()[i][1:]).mid() for s in lines if s.startswith('stride') for i in (3,7,11)]
g0=A('0.01816011956356921901315659688').mid()
def center(k):return z0[3*k:3*k+3]+[g0]
def domain(k):return [x+A(0,r) for x,r in zip(center(k),[.00005,.00004,.001,2e-7])]
def ids(d,n):return sorted((p for p in itertools.product(range(n+1),repeat=d) if sum(p)<=n),key=sum)
def setup(n):
    global ix,M,mul,trig
    ix=ids(3,n);M=len(ix)
    mul=[];trig=[]
    for p in ix:
        pairs=[(i,ix.index(tuple(x-y for x,y in zip(p,q)))) for i,q in enumerate(ix) if all(x>=y for x,y in zip(p,q))]
        mul.append(pairs)
        j=next((i for i,x in enumerate(p) if x),0)
        trig.append((p[j],[(a,b,ix[a][j]) for a,b in pairs if ix[a][j]]))
def times(a,b):return [sum(a[i]*b[j] for i,j in pairs) for pairs in mul]
def sc(a):
    s=[a[0].sin()];c=[a[0].cos()]
    for m,pairs in trig[1:]:
        s.append(sum(a[i]*c[j]*l for i,j,l in pairs)/m)
        c.append(-sum(a[i]*s[j]*l for i,j,l in pairs)/m)
    return s,c
def var(x,i):return [x]+[A(int(sum(p)==1 and p[i])) for p in ix[1:]]
def sub(a,b):return [x-y for x,y in zip(a,b)]
def rhs(Y,g):
    x,v,p,u=[Y[j*M:(j+1)*M] for j in range(4)]
    s,c=sc(sub(x,g))
    return v+s+u+sub(s,times(sub(c,times(v,v)),sc(p)[0]))
def coeff(y,g,n):
    ctx.cap=n+1
    Y=[S([v]) for v in y];G=[S([v]) for v in g]
    for j in range(1,n+1):
        ctx.cap=j+1
        Y=[S([v])+f.integral() for v,f in zip(y,rhs(Y,G))]
    return Y
def prior(y,g,h):
    t=A(0).union(h)
    B=[x+t*f for x,f in zip(y,rhs(y,g))]
    for _ in range(60):
        U=[x+A(0,.15*float(x.rad())+1e-27) for x in B]
        B=[x+t*f for x,f in zip(y,rhs(U,g))]
        if all(x.contains_interior(b) for x,b in zip(U,B)):return U
    raise ValueError('prior')
def calc(k,outer):
    setup(6 if outer else 5)
    N=12 if outer else 18
    x,v,T,g=domain(k) if outer else center(k)
    x=var(x,0);v=var(v,1);g=var(g,2)
    p=[2*a for a in x]
    y=x+v+p+times(sub(var0(),sc(p)[1]),v)
    t=A(0);tail=100
    while True:
        last=not (T.lower()-t>A(1)/8)
        h=T-t if last else A(1)/8
        need(h>0,'step')
        B=prior(y,g,h)
        C=coeff(y,g,N);R=coeff(B,g,N+1)
        def val(i,s):
            a=R[i][N+1]
            for j in range(N,-1,-1):a=a*s+C[i][j]
            return a
        if outer:
            for j in range(16):
                l=h.upper()/16;s=(l*j).union(l*(j+1))
                X,V,P,U=[val(i*M,s) for i in range(4)]
                H=P-2*X;D=U-2*V
                if t+s<T.lower()-A(1)/4:
                    need(H>0 or H<0 or (X>0 and D<0) or (t==0 and j==0 and D>0),'contact',k,t,j,X,D,H)
                else:
                    need(X<0 and D>0,'tail',k,t,j,X,D)
                    tail=min(tail,float(D.lower()))
        y=[val(i,h) for i in range(len(y))]
        if last:break
        t+=h
    n=6 if outer else 5
    Y=coeff(y,g,n)
    x,v,p=[Y[i*M:(i+1)*M] for i in range(3)]
    X=[2*a for a in x]
    F=[[-a for a in x],times(v,sc(X)[1]),sub(p,X)]
    return dict(tail=tail,coefs=[[enc(row[ix.index((i,j,l))][r]) for i,j,r,l in ids(4,n) if not outer or i+j+r+l==n] for row in F])
def var0():return [A(1)]+[A(0)]*(M-1)
def file(k,o):return root/'logs'/f'm{k}-{o}.json'
def run(i):
    k,o=divmod(i,2);path=file(k,o)
    if path.exists():return plan.read(path)['cpu']
    start=time.process_time()
    d=calc(k,o);d.update(cpu=time.process_time()-start,k=k,o=o)
    plan.save(path,d)
    print(k,o,d['cpu'],d['tail'],flush=True)
    return d['cpu']
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:print(sum(pool.map(run,range(8))))
