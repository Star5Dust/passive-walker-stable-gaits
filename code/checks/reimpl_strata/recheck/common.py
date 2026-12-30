"""Common part of the separate recheck. Reads ../out/state only and imports nothing from ../code."""
import json,sys,os,time,ctypes
from fractions import Fraction as Q
from pathlib import Path
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[v]='1'
ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1),0x4000)   # BELOW_NORMAL
import numpy as np
HERE=Path(__file__).resolve().parent
ST=HERE.parent/'out'/'state'
def load(k):return json.loads((ST/(k+'.json')).read_text(encoding='utf8'))
X0,DX=Q('.19'),Q('.13'); R0,DR=Q('.016'),Q('.093')
RS=Q('.05'); EE=Q('.00032'); PAD=Q('1e-10'); LIM=(Q('.410'),Q('1.030'),Q('1.880'))
Jlo,Jhi=Q('.0165'),Q('.028')
def gam(z):return Q('.018')*(Q('1.065')+Q('.095')*z)**3
def grid(n):
    """Binary64 cell centers and half-widths of the program, rebuilt from the formula. Every cell must contain the nominal closed cell (Fraction)."""
    out=[]
    for a,b,o,d in ((.19,.32,X0,DX),(.016,.109,R0,DR)):
        h=(b-a)/n; w=h/2*(1+1e-9); C=[a+(i+.5)*h for i in range(n)]
        for i,c in enumerate(C):
            assert Q(c)-Q(w)<=o+d*i/n and Q(c)+Q(w)>=o+d*(i+1)/n,(n,i)
        out.append((np.array(C),h,w))
    return out
def rows(key,n):
    """Join the parts of a level. They must follow each other without gaps."""
    P=sorted((int(p.stem.split('-part')[1]),p) for p in ST.glob(f'{key}-{n}-part*.json'))
    out=[];init=0
    for start,p in P:
        assert start==len(out),('parts do not join',p.name,len(out))
        rec=json.loads(p.read_text(encoding='utf8')); assert rec['rows']; out+=rec['rows']; init+=rec['initial']
    return out,init,len(P)
def sub(I):return np.concatenate([2*I+np.array(q) for q in ((0,0),(0,1),(1,0),(1,1))])
def cells(key):
    """Yield (n, I, rows, first failures, parts, record) level by level. I consists of the quarters of the cells kept before, at first of all cells."""
    n=64 if key=='L' else 32; I=np.array([(i,j) for i in range(n) for j in range(n)])
    while (ST/f'{key}-{n}.json').exists():
        S=load(f'{key}-{n}'); R,init,parts=rows(key,n)
        yield n,I,R,init,parts,S
        K=np.array(S['I']); I=sub(K); n*=2
def tarjan(N,src,dst):
    """Iterative Tarjan search. Returns component numbers and whether a cell is cyclic."""
    o=np.argsort(src,kind='stable'); D=dst[o].tolist(); ptr=np.searchsorted(src[o],np.arange(N+1)).tolist()
    num=[-1]*N;low=[0]*N;comp=[-1]*N;st=[];c=0;nc=0;size=[]
    for r in range(N):
        if num[r]>=0:continue
        num[r]=low[r]=c;c+=1;st.append(r);work=[[r,ptr[r]]]
        while work:
            v,p=work[-1]
            if p<ptr[v+1]:
                work[-1][1]+=1;w=D[p]
                if num[w]<0:num[w]=low[w]=c;c+=1;st.append(w);work.append([w,ptr[w]])
                elif comp[w]<0:low[v]=min(low[v],num[w])
            else:
                work.pop()
                if work:low[work[-1][0]]=min(low[work[-1][0]],low[v])
                if low[v]==num[v]:
                    k=0
                    while True:
                        w=st.pop();comp[w]=nc;k+=1
                        if w==v:break
                    size.append(k);nc+=1
    comp=np.array(comp);cyc=np.array(size)[comp]>1;cyc[src[src==dst]]=True
    return comp,cyc
U0=2.**-53
def edges(n,I,O,G):
    """Candidates from the closed rectangle (1e-6 cells wider). An edge is dropped only if the parallelogram inequality L>R is certain.
    Rounding bound 40 u S, S the sum of the absolute values of the terms. Edges within the bound are kept."""
    (cx,hx,wx),(cr,hr,wr)=G
    i0=np.maximum(0,np.ceil((O[:,14]-.19)/hx-1e-6)-1).astype(int);i1=np.minimum(n-1,np.floor((O[:,15]-.19)/hx+1e-6)).astype(int)
    j0=np.maximum(0,np.ceil((O[:,16]-.016)/hr-1e-6)-1).astype(int);j1=np.minimum(n-1,np.floor((O[:,17]-.016)/hr+1e-6)).astype(int)
    a=np.maximum(0,i1-i0+1);b=np.maximum(0,j1-j0+1);m=a*b
    s=np.repeat(np.arange(len(I)),m);k=np.arange(m.sum())-np.repeat(np.cumsum(m)-m,m)
    p=i0[s]+k//b[s];q=j0[s]+k%b[s]
    idx=np.full((n,n),-1);idx[I[:,0],I[:,1]]=np.arange(len(I));d=idx[p,q];f=d>=0;s,d=s[f],d[f]
    c0,c1,A,B,C,D,e0,e1=O[s,:8].T;y1=cx[I[d,0]];y2=cr[I[d,1]]
    det=abs(A*D-B*C);sd=abs(A*D)+abs(B*C)
    gap=[];err=[]
    for u,v,w in ((-C,A,wr),(-D,B,wx)):
        L=abs(u*(y1-c0)+v*(y2-c1));R=det*w+abs(u)*(e0+wx)+abs(v)*(e1+wr)
        S=abs(u)*(abs(y1)+abs(c0)+e0+wx)+abs(v)*(abs(y2)+abs(c1)+e1+wr)+sd*w
        gap.append(L-R);err.append(40*U0*S+1e-300)
    gap=np.array(gap);err=np.array(err)
    rej=(gap>err).any(0);prog=(gap>1e-12).any(0)
    return s,d,rej,prog,gap,err
def exact(O,I,s,d,G,which):
    """Check inequality number which, L>R, with Fraction."""
    (cx,_,wx),(cr,_,wr)=G
    c0,c1,A,B,C,D,e0,e1=map(Q,map(float,O[s,:8]));wx,wr=Q(wx),Q(wr);y1,y2=Q(float(cx[I[d,0]])),Q(float(cr[I[d,1]]))
    u,v,w=((-C,A,wr),(-D,B,wx))[which]
    return abs(u*(y1-c0)+v*(y2-c1))>abs(A*D-B*C)*w+abs(u)*(e0+wx)+abs(v)*(e1+wr)
