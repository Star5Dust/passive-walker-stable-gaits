import sys, os, shutil, subprocess, contextlib
from pathlib import Path
if not __debug__: raise RuntimeError("Enable assertions")
root=Path(__file__).resolve().parent
src=root/'snapshot'
dest=root/'replay'
(dest/'snapshot/logs').mkdir(exist_ok=True,parents=True)
os.chdir(dest)
logs=Path('logs')
logs.mkdir(exist_ok=True)
sys.path[:0]=[str(src/'code'),str(src/'snapshot/p4code')]
os.environ['PYTHONPATH']=sys.path[1]
import check
from check import *
import flint
def runfile(name,n=''):
    with (logs/(name+str(n)+'.txt')).open('w') as f:
        subprocess.run([sys.executable,'-B',str(src/'code'/(name+'.py'))]+([str(n)] if n else []),stdout=f,check=True)
def between(v,l,h):
    assert A(l)<v and v<A(h),(l,v,h)
def audit(n):
    X,g,k=data(n)
    assert (len(X)-n-1,k,k-n)==((52,39,38) if n==1 else (98,72,70))
    print('case',n,'g',float(g).hex(),'row',k,'orbit index',k-n,'correct/printed angle',X[k][0],X[k+n][0])
    rows=[list(map(A,json.loads(l))) for l in (logs/f'jets{n}.jsonl').read_text().splitlines()]
    J=[[Jet2(row[i],row[i+1:i+4],row[i+4:i+10],3) for i in (5,15)] for row in rows]
    r,b,a,d,R=map(A,['2e-9','3e-14','2e-12','4e-12','1.5e-10'])
    radii=[r]*n+[A('5e-11')]*(len(X)-n)
    assert norm(col([abs(X[-1][i]-X[0][i]) for i in range(2)]))+radii[-1]<r
    print('terminal box offset incl radius',max(abs(X[-1][i]-X[0][i]) for i in range(2))+radii[-1])
    margins=[]
    for i,x in enumerate(X):
        m=jet([v+ball(radii[i]) for v in x],g+ball(b),'events')
        assert all(0<t and t<10 for t in m) and m[4]>A('.452') and m[6]>A('.238'),(i,m)
        margins.append(m)
    print('events all',len(X),*[min(v) for v in zip(*margins)])
    D=[dp(expand(j,radii[i],b)) for i,j in enumerate(J)]
    det=min(u.det().lower() for u in D)
    print('det incl terminal by containment',det)
    assert det>A('.138')
    out={}
    def capture(tag,*args):
        print(tag,*args)
        out.setdefault(tag,[]).append(args)
    check.print=capture
    with (logs/f'check{n}.txt').open('w') as f,contextlib.redirect_stdout(f):
        check.run(n)
    u,s,_=out['tight'][0]
    assert s<0 and u<0
    between(-s,*([ '.166744812','.166744828'] if n==1 else ['.04697732','.04697748']))
    between(-u,*(['1.642249141','1.642249159'] if n==1 else ['1.69299387','1.69299413']))
    pb=out['periodic'][0][1]
    assert pb<A('2e-13')
    if n==2:
        sep=abs(X[1][0]-X[0][0])-2*pb
        wrong=abs(X[k+n][0]-X[0][0])+a+pb
        print('phase separation lower',sep,'printed k phase0 upper',wrong)
        assert sep>A('.02') and wrong<A('.0028')
    B,C,e,c,H,m,ft,ftt,fg,ftg=out['tail'][0]
    assert ft<A('.004') and fg<A('.004')
    L=B
    for j in range(n+1):
        bound=pb+norm(L)*R
        print('C2 image power',j,'distance upper',bound)
        assert bound<r
        if j<n:L=D[j]*L
    assert 2*d<radii[-1]
    gap=min((abs(X[k][0]-x[0])-a-pb).lower() for x in X[:n])
    print('C5 gap lower',gap)
    assert gap>A('.0028')
    yy,v,w,_,_,dgap=out['solutions'][0]
    between(dgap,*(['-.30212','-.30210'] if n==1 else ['-.22426','-.22414']))
    lo,hi=out['second'][0][:2]
    assert lo>A('51.97' if n==1 else '59.57') and hi<A('54.92' if n==1 else '59.64')
    ra,rb=[z[1] for z in out['ratio']]
    shift=yy+v*a*ra+w*b*rb
    L=eye(2)
    for j in range(k,k+n):L=dp(expand(J[j],d,b))*L
    t=L[0,0]+L[0,1]*out['slope'][0][0]
    print('printed section: tangency shift upper',shift,'angle derivative',t,'det',L.det())
    assert shift<a and t<0 and L.det()>0
    print('PASS corrected section',k-n)
def main():
    print(sys.version,flint.__version__,np.__version__,ctx.prec)
    for n in (1,2):
        shutil.copyfile(src/f'snapshot/logs/fold{n}.npz',f'snapshot/logs/fold{n}.npz')
        if '--generate' in sys.argv:runfile('generate',n)
        p=logs/f'jets{n}.jsonl'
        assert p.read_bytes()==(src/p).read_bytes(),p
        print(p,'byte-identical')
    runfile('events')
    runfile('nontrivial')
    assert (logs/'nontrivial.txt').read_text().split()==(src/'logs/nontrivial.txt').read_text().split()
    print('nontrivial identical modulo whitespace')
    for n in (1,2):audit(n)
    print('PASS')
with (logs/'audit.txt').open('w') as f,contextlib.redirect_stdout(f):
    main()
