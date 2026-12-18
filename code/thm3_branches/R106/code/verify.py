from birth import *
from jets import Jet1 as D
def dual(x,y=Z):return D(x,[y])
class Pair:
    def __init__(self,e,o):self.e=e;self.o=o
    def __add__(x,y):return Pair(x.e+y.e,x.o+y.o)
    def __sub__(x,y):return Pair(x.e-y.e,x.o-y.o)
    def __mul__(x,y):return Pair(x.e*y.e+bb*x.o*y.o,x.e*y.o+x.o*y.e)
    def __truediv__(x,y):
        den=y.e*y.e-bb*y.o*y.o
        need(den.v>0,'den')
        return x*Pair(y.e/den,(-y.o)/den)
def jury(data,w,b,s):
    global bb
    bb=dual(b,O)
    one=Pair(dual(O),dual(Z));zero=Pair(dual(Z),dual(Z))
    prod=np.array([[one,zero],[zero,one]])
    det=one;hp=10;Ps=[]
    for k,(G,H) in enumerate(data):
        t=k*3
        m=s[t:t+3]+[s[-1]];d=([Z]+s[12:23])[t:t+3]+[Z]
        def grad(i,j):
            e,o,u,v=G[j][i]
            for l in range(4):
                a,c=H[tuple(sorted((j,l)))][i][:2]
                u+=a*m[l]+b*c*d[l];v+=c*m[l]+a*d[l]
            return Pair(dual(e,u),dual(o,v))
        L=[[grad(i,j) for j in range(3)] for i in range(3)]
        h=L[2][2];hp=min(hp,lo(h.e.v-ball(b.abs_upper().sqrt())*h.o.v))
        P=np.array([[L[i][j]-L[i][2]*(L[2][j]/h) for j in range(2)] for i in range(2)])
        det=det*(P[0,0]*P[1,1]-P[1,0]*P[0,1])
        Ps.append(P)
    S=seed.bases_qr([np.array([[float(x.e.v.mid()) for x in row] for row in P]) for P in Ps])
    def lift(a):return np.array([[Pair(dual(x),dual(Z)) for x in row] for row in a])
    for k,P in enumerate(Ps):
        a=Mat(S[(k+1)%4].tolist())
        prod=(lift(a.inv().tolist())@P@lift(Mat(S[k].tolist()).tolist()))@prod
    tr=sum((prod[i,j].e*prod[j,i].e-bb*prod[i,j].o*prod[j,i].o for i in range(2) for j in range(2)),dual(Z))
    de=det.e*det.e-bb*det.o*det.o
    return (de-tr).d[0],1+tr.v+de.v,1-de.v,hp
def face(w,U,K):
    return [[pack(x) for x in [(c-r.rad()).upper(),(c+y).lower(),(c+y).upper(),(c+r.rad()).lower()]] for c,r,y in zip(w,U,K)]
def box(l,h):
    t0=time.process_time()
    b=l.union(h);c=b.mid()
    w=solve(c,start());F,J,B,_=system(w,c)
    C=mid(mid(J).inv())
    v=vec(-C*B)
    U=[ball((abs(x)+([500,500,7000]*4+[20000,400000,20000]*4)[i] if i<23 else A(200))*b.rad()*2) for i,x in enumerate(v)]
    W=vec(col(w)+col(U))
    _,J,B,data=system(W,b,True)
    R=I-C*J
    lip=vec(R*col(U))
    def ratio(V):return max(hi(x.abs_upper()/r.rad()) for x,r in zip(V,U))
    def inside(V,tag):need(all(r.contains_interior(x) for x,r in zip(V,U)),tag,ratio(V))
    inside(lip,'lip')
    f=-C*F;g=-C*B
    K=vec(f+g*(b-c)+col(lip))
    inside(K,'K')
    def edge(p):
        u=col(K)
        for _ in range(6):u=f+g*(p-c)+R*u
        return face(w,U,vec(u))
    bound=max((x.abs_upper()/(r.rad()-y.abs_upper())).upper() for x,r,y in zip(vec(g),U,lip))
    u=col([ball(r.rad()*bound) for r in U])
    for _ in range(8):u=g+R*u
    s=vec(u)
    dq,qm,qd,hp=jury(data,w,b,s)
    out=dict(lip=ratio(lip),K=ratio(K),dg=bounds(s[-1]),dq=bounds(dq),qm=lo(qm),qd=lo(qd),hp=hp)

    need(s[-1]>0 and dq>0 and qm>0 and qd>0 and hp>0,'sign',out)
    out.update(left=edge(l),right=edge(h),cpu=time.process_time()-t0)
    return out
if __name__=='__main__':
    for n in (1,10,100):
        try:print(n,box(Z,A('9e-10')/n)['cpu'])
        except ValueError as e:print(n,e)

