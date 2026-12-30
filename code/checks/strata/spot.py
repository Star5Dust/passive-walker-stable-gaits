from check import *
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'thm2_horseshoe/code'))
import rig
import math
ctx.prec=112
rig.NORD=16
def guess(t,w,g):
    def F(y):
        a,b,c,d=y
        return b,math.sin(a-g),d,math.sin(a-g)+(b*b-math.cos(a-g))*math.sin(c)
    y=t,w,2*t,(1-math.cos(2*t))*w
    def shift(z,h):return tuple(a+h*b for a,b in zip(y,z))
    h=1/128
    for i in range(1024):
        prev=y[2]-2*y[0]
        p=F(y);q=F(shift(p,h/2));r=F(shift(q,h/2));u=F(shift(r,h))
        y=shift([a+2*b+2*c+d for a,b,c,d in zip(p,q,r,u)],h/6)
        val=y[2]-2*y[0]
        if prev<0<=val:
            z=-prev/(val-prev)
            for _ in range(4):
                res=prev+(val-prev)*z*z*(3-2*z)+h*z*(1-z)*((1-z)*(p[2]-2*p[0])-z*(y[3]-2*y[1]))
                z-=res/(val-prev)
            return (i+z)*h
    raise ValueError
def spot(label,k,n,i,j):
    s=S if k<0 else box(2,k,48,True)
    l,Z,x,r=inputs(i,j,n,s,True)
    g=A('.018')*s**3;t=s*x
    w=-(2*(r*t*t+1-(t-g).cos())).sqrt()
    tc=guess(*map(float,(t,w,g)))
    D=rig.stride([t,w],[[1,0],[0,1]],[0,0],g,0,tc,1e-9)
    b,o=[A(c)+err for c,err in zip(D['pc'],D['err'])]
    X=b/s;R=(o*o/2+(b-g).cos()-1)/(b*b)
    Y=[[X],[R]]
    for dt,dr,dg,ds in [(s,0,0,0),(0,1,0,0),(x,0,3*g/s,1)]:
        dw=(t*t*dr+2*r*t*dt+(t-g).sin()*(dt-dg))/w
        db,do=[sum(D['DP'][a,h]*val for h,val in enumerate([dt,dw,dg])) for a in (0,1)]
        Y[0].append((db-X*ds)/s)
        Y[1].append((o*do-(b-g).sin()*(db-dg))/(b*b)-2*R*db/b)
    zs=(*Z,(s-C[l][2])/W[l][2])
    gaps=[];radii=[]
    for c in range(2):
        for d in (-1,0,1,2):
            if d<2:T=evaluate(l,s,Z,c,d)
            else:
                poly=sum(a*zs[0]**u*zs[1]**v*h*zs[2]**(h-1) for (u,v,h),a in P[l][c].items() if h)
                T=(poly+A(0,(E[l][c]/(1-abs(zs[2]).upper())).upper()))/W[l][2]
            y=Y[c][d+1]
            finite(T,y)
            assert T.overlaps(y) and T.contains(y.mid()),(label,k,i,j,c,d,T,y)
            gaps.append((T.rad()-abs(T.mid()-y.mid())).lower())
            radii.append(y.rad())
    assert min(gaps)>0
    print(label,k,n,i,j,l,'gap',float(min(gaps)),'rad',float(max(radii)),flush=True)
    return min(gaps),max(radii)
if __name__=='__main__':
    if not __debug__:raise RuntimeError
    lines=(Path(__file__).resolve().parent/'logs/points.txt').read_text().splitlines()
    assert len(set(lines))==70 and Counter(line.split()[0] for line in lines)==dict(gone=20,keep=20,**{'0':10,'10':10,'11':10})
    res=[]
    for line in lines:
        a,*rest=line.split()
        res.append(spot(a,*map(int,rest)))
    print('minimum gap',min(a for a,b in res),'max radius',max(b for a,b in res),'seconds',time.monotonic()-start,sha)
