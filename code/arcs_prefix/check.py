"""Prefix bounds at gamma = 0.028 (lemma on prefixes of the section on stable arcs; primary program).

Run from the distribution root:   python -B arcs_prefix/check.py [--cells FILE] [--orbits FILE] [--wrong]
  --cells FILE   read the retained cells from FILE (written by cells.py) instead of thm2_horseshoe/logs/link.npz
  --orbits FILE  optional spot check of the bookkeeping against a CSV file of numerical periodic orbits
  --wrong        negative control: seam 0.04 instead of 0.05; must fail
Inputs: thm2_horseshoe/logs/ext_c2.npz, thm2_horseshoe/code/hsets_g028.json and the list of retained cells.
Nothing is written.  Do not run with -O.
"""
import time,os,sys,json,csv,itertools
start=time.perf_counter()
for k in ('OPENBLAS','OMP','MKL'):os.environ[k+'_NUM_THREADS']='1'
from pathlib import Path
from flint import arb as A,ctx
import numpy as np
ctx.prec=112
base=Path(__file__).resolve().parent
def require(b,msg):
    if not b: raise ValueError(msg)
def find_root():
    # distribution root = the folder that contains thm2_horseshoe; in the code archive it is the parent of this folder
    for a in base.parents:
        for c in (a,a/'code'):
            if (c/'thm2_horseshoe/logs/ext_c2.npz').is_file():return c
    raise ValueError('distribution root not found')
folder=find_root()/'thm2_horseshoe'
args=sys.argv[1:]
def option(name):
    if name not in args:return None
    i=args.index(name); require(i+1<len(args),'usage: '+name+' FILE')
    value=Path(args[i+1]); del args[i:i+2]
    return value
cells_file=option('--cells'); orbits_file=option('--orbits')
require(set(args)<={'--wrong','--pilot'},'usage: check.py [--cells FILE] [--orbits FILE] [--wrong]')
G=A('.028'); s=(G/A('.018')).root(3); S=(s-A('1.1'))/A('.0625')
z=(s-A('1.065'))/A('.095')
def poly(line):
    v=A(0)
    for c in reversed(line.split()): v=v*z+A(c)
    return v
X,H,f,g,h=map(poly,['.2507425 -.0006493 -.0000267','.04024655 -.0010749 -.0000474',
 '.54747 -.06766 .01353 -.00742 .00352','10.45 -3.45 1.55 -.55','24 -6.5 2.5'])
data=np.load(cells_file if cells_file else folder/'logs/link.npz')
n=int(data['n']); J=list(map(tuple,data['J'].tolist()))
require(n==3072 and len(set(J))==len(J)==7388,'archive')
shapes=json.loads((folder/'code/hsets_g028.json').read_text())
def symbol(x,r):
    th=x*s
    b=th-(2*(r*th*th+2*((th-G)/2).sin()**2)).sqrt()
    for q,d in shapes.items():
        (a,c),(l,m)=[list(map(A,row)) for row in d['A']]
        y=th-A(d['zr'][0]); w=b-A(d['zr'][1]); D=a*m-c*l
        if all(A(lo)<v<A(hi) for v,(lo,hi) in [((m*y-c*w)/D,d['al']),((a*w-l*y)/D,d['be'])]):return q
    raise ValueError('N inclusion')
d=np.load(folder/'logs/ext_c2.npz')
ex=[p for i in range(5) for p in itertools.product(range(i+1),repeat=3) if sum(p)==i]
models={}
for key,P in zip(d['keys'].tolist(),d['p']):
    i,j,k,nx,nr,ns=key
    if k<S*ns<k+1:
        require(n%nx==n%nr==0 and np.isfinite(P).all() and min(P[1:,-1])>=0,'model')
        models[nx,nr,i,j]=(2*(S*ns-k)-1,[(list(map(A,row[:len(ex)].tolist())),A(0,float(row[-1]))) for row in P[1:]])
sizes=set(t[:2] for t in models)
print('cells read from','the file given by --cells' if cells_file else 'thm2_horseshoe/logs/link.npz')
print('processes=1 gamma=0.028 link=[0.0279949,0.0280051] n=',n,'J=',len(J),'s=',s,'models=',len(models))
def floor(a): return int(a.lower().floor().unique_fmpz())
def box(i,n):return A(2*i+1,1)/(2*n)
def cell(ij,N):
    i,j=ij
    x=A('.19')+A('.13')*box(i,N); r=A('.016')+A('.093')*box(j,N)
    q=symbol(x,r)
    t=x-X; v=t.max(A('-.0045')).min(A('.023'))
    require(1+h*v>0,'denominator')
    u=r-H+f*v-g*v*v/(1+h*v)
    for nx,nr in sizes:
        a=i*nx//N;b=j*nr//N
        if (nx,nr,a,b) in models:break
    else:raise ValueError('coverage')
    C,P=models[nx,nr,a,b]
    coords=[A(2*(i*nx-a*N)+nx-N,nx)/N,A(2*(j*nr-b*N)+nr-N,nr)/N,C]
    powers=[[A(1),y,y*y,y*y*y,(y*y)*(y*y)] for y in coords]
    mon=[powers[0][l]*powers[1][m]*powers[2][k] for l,m,k in ex]
    def grid(model,lo,width):
        p,e=model
        y=(sum((a*b for a,b in zip(p,mon)),e)-A(lo))*N/A(width)
        return range(max(0,-floor(-y.lower())-1),min(N,floor(y.upper())+1))
    return q,r,t,u,grid(P[0],'.19','.13'),grid(P[1],'.016','.093')
def samples(N):
    with open(orbits_file) as fp:
        for row in csv.DictReader(fp):
            w=row['word']; require(len(w)==len(row['x'].split())==len(row['r'].split()),'csv')
            for i,(x,r) in enumerate(zip(map(float,row['x'].split()),map(float,row['r'].split()))):
                yield (int((x-.19)*N/.13),int((r-.016)*N/.093)),(w*6)[i:i+5]
if '--pilot' in args:
    require(orbits_file,'--pilot needs --orbits FILE')
    cells={}
    for ij,w in samples(n):
        if w.startswith(('00001','0001')):cells[ij]=w[:4] if w[3]=='1' else w
        if len(cells)>=120:break
    T=time.perf_counter()
    vals=[(w,cell(ij,n)) for ij,w in cells.items()]
    for word in ('00001','0001'):
        margins=[floor((u if word=='00001' else -u-A('.00032'))*10**9) for w,(_,r,t,u,_,_) in vals if w==word]
        print('pilot',word,len(margins),'margin units 1e-9',min(margins))
    print('cells',len(vals),'cell seconds',time.perf_counter()-T,'elapsed',time.perf_counter()-start)
    sys.exit()
def run(J,N):
    B={ij:cell(ij,N) for ij in J}
    out={ij:{p for p in itertools.product(*b[4:]) if p in B} for ij,b in B.items()}
    inc={ij:set() for ij in B}
    for i in out:
        for j in out[i]:inc[j].add(i)
    todo=[i for i in B if not out[i] or not inc[i]]
    while todo:
        i=todo.pop()
        if i not in B:continue
        del B[i]
        for j in out[i]:
            inc[j].remove(i)
            if not inc[j]:todo.append(j)
        for j in inc[i]:
            out[j].remove(i)
            if not out[j]:todo.append(j)
    print('N',N,'input',len(J),'core',len(B),'edges',sum(len(out[i]) for i in B))
    C={q:{i for i in B if B[i][0]==q} for q in '01'}
    for w in ['01','001','0001','00001','00','000','0000','00000']:
        C[w]={i for i in C['0'] if out[i]&C[w[1:]]}
    if orbits_file:
        count=0
        for i,w in samples(N):
            require(i in C[w[:w.index('1')+1] if '1' in w else w],('sample',i,w))
            count+=1
        print('optional spot check: CSV cells and prefixes PASS',count)
    else:print('optional spot check against numerical orbits: not requested')
    results=[]
    def test(w,name,fn):
        margin=min(floor(fn(*B[i][1:4])*10**9) for i in C[w])
        direction='<' if '<' in name else '>'
        threshold={'r':seam_int,'u':(-320000 if direction=='<' else (0 if w=='00001' else 320000)),'abs(u)':320000,'t':(23000000 if direction=='<' else -4500000)}[name.split(direction)[0]]
        limit=threshold+(-margin if direction=='<' else margin)
        print(w,name,'bound',direction+'=',limit,'cells',len(C[w]),'margin>=',margin,'x1e-9', 'PASS' if margin>0 else 'FAIL')
        results.append(margin)
    seam_int=40000000 if '--wrong' in args else 50000000
    seam=A(seam_int)/10**9
    test('0','r<'+str(seam_int)+'e-9',lambda r,t,u:seam-r)
    test('1','r>'+str(seam_int)+'e-9',lambda r,t,u:r-seam)
    for k in range(4):
        test('0'*k+'1',['u>0.00032','u<-0.00032'][k%2],lambda r,t,u:(-1)**k*u-A('.00032'))
    test('00001','u>0',lambda r,t,u:u)
    test('00000','abs(u)<0.00032',lambda r,t,u:A('.00032')-abs(u))
    for w in ('00001','00000'):
        test(w,'t>-0.0045',lambda r,t,u:t+A('.0045'))
        test(w,'t<0.023',lambda r,t,u:A('.023')-t)
    print('minimum margin units 1e-9',min(results))
    return min(results)>0,list(B)
ok,J=run(J,n)
print('elapsed seconds',time.perf_counter()-start)
sys.exit(0 if ok else 1)
