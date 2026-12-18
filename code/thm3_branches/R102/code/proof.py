import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[key]='1'
import seed, pw, jets, time
import numpy as np
from flint import ctx,arb as A,arb_mat as Mat
ctx.prec=112
ctx.threads=1
UNIT=1<<60
g3=seed.g3
end=round(seed.g4*UNIT)
I=Mat([[int(i==j) for j in range(24)] for i in range(24)])
def check(ok,msg):
    if not ok: raise ValueError(msg)
def local(v,k):return [v[k],v[k+1],v[-1],v[k+2]]
def col(v):return Mat([[x] for x in v])
def vec(m):return [r[0] for r in m.tolist()]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def ball(r):return A(0,r.abs_upper())
def mid(x):return float(x.mid())
def lower(x):return float(x.lower())
def det(Z):return Z[0,0]*Z[1,1]-Z[1,0]*Z[0,1]
checkpoint=lambda:None
def evaluate(w,first,n):
    jets.first=first
    pw.M=4 if first else 10
    pw.N=n
    out=[]
    for k in range(0,24,3):
        checkpoint()
        out.append(pw.evaluate(*local(w,k),keep=not first))
    return out
def strike(e,T):
    out=[]
    check(T>1 and e['dhf'].v>0,'impact')
    for st in e.pop('steps'):
        for i in range(16):
            h=st.h.upper()/16;s=(i*h).union((i+1)*h)
            x,v,p,y=[st.val(j,s) for j in (0,10,20,30)]
            H=p-2*x;d=y-2*v
            if st.t0+s<T.lower()-A(1)/4:
                ok=H>0 or H<0 or (x>0 and d<0) or (st.t0==0 and i==0 and d>0)
            else:
                ok=x<0 and d>0;out.append(lower(d))
            check(ok,'early contact')
    return min(out)
def build(w,n):
    P=evaluate(w,True,n)
    B=Mat(24,24);G=Mat(24,1);F=Mat(24,1)
    for k in range(24):
        j=k//3*3;i=k%3;f=P[j//3]['G'][i]
        F[k,0]=f.v;G[k,0]=f.d[2]
        for l,c in enumerate([0,1,3]):B[k,j+l]=f.d[c]
        if i<2:
            B[k,k]+=A(1);B[k,(k+3)%24]=-1
            F[k,0]+=w[k]-w[(k+3)%24]
    C=Mat([[x.mid() for x in row] for row in B.inv().tolist()])
    v=[-x.mid() for x in vec(C*G)]+[A(1)]
    return P,C,F,B*col(v[:-1])+G,I-C*B,v
def matrix(q,a):
    return np.array([[dot(x.d,a) for x in row] for row in q['DP']])
def basis(J):
    S=seed.bases_qr([np.vectorize(mid)(j) for j in J])
    S=[np.vectorize(A,otypes=[object])(s) for s in S]
    U=[]
    for s in S:
        d=det(s)
        check(abs(d)>0,'singular QR')
        U.append(np.array([[s[1,1],-s[0,1]],[-s[1,0],s[0,0]]])/d)
    return S,U
def pack(x):
    m,e=x.man_exp()
    return [int(m),int(e)]
def face(w,v,r,K,t):
    out=[]
    for x,y,b,k in zip(w,v,r,K):
        c=x+y*t
        # inner uniqueness interval, outer root interval
        out.append(list(map(pack,[(c-b.rad()).upper(),(c+k).lower(),(c+k).upper(),(c+b.rad()).lower()])))
    return out
def anchor(w,v,r,l,h):
    lines=(seed.src/'crit8_hp_output.txt').read_text().splitlines()
    z=[A(s.split()[i][1:])+A(0,'1e-26') for s in lines if s.startswith('stride') for i in (3,7,11)]
    g=A('0.01826481185048162581741305785228502086766')+A(0,'1e-39')
    check(len(z)==24 and g>l and g<h,'critical slope')
    margins=[b.rad()-abs(p-x-y*(g-w[-1])) for p,x,y,b in zip(z,w,v,r)]
    check(all(a>0 for a in margins),'critical orbit')
    return min(map(lower,margins))
def trial(data,w,Q,lo,hi,terminal):
    P,C,F,L,R,v=data
    W,E,tail=Q
    l=A(lo)/UNIT;h=A(hi)/UNIT;t=ball((h-l)/2)
    check(w[-1]==(l+h)/2,'midpoint')
    r=[ball((abs(x)+[1,1,20][i%3])*t.rad()/32) for i,x in enumerate(v[:-1])]+[A(0)]
    check(all(b.contains(x+y*t+z) for b,x,y,z in zip(W,w,v,r)),'domain')
    gap=W[0]-W[12]
    check(gap>0,'period')
    # precondition before multiplying by independent interval coordinates
    HV=Mat(24,25);HU=Mat(24,25)
    for k,q in enumerate(E):
        a=local(v,3*k);b=local(r,3*k)
        for i,row in enumerate(q['DGj']):
            for j,x in zip([3*k,3*k+1,24,3*k+2],row):
                HV[3*k+i,j]=dot(x.d,a)
                HU[3*k+i,j]=dot(x.d,b)
    M=C*HV;N=C*HU
    T=Mat([[t*M[i,j] for j in range(24)] for i in range(24)])
    D=Mat([[N[i,j] for j in range(24)] for i in range(24)])
    A1=R-T-D
    lip=vec(A1*col(r[:-1]))
    ratio=lambda xx:max(float((x.abs_upper()/b.rad()).upper()) for x,b in zip(xx,r))
    check(all(b.contains_interior(x) for x,b in zip(lip,r)),('lip',ratio(lip)))
    f0=-C*F;f1=-C*L;f2=-(M*col(v))/2
    def image(s,b):
        return vec(f0+f1*s+f2*s*s+(R-Mat([[s*M[i,j] for j in range(24)] for i in range(24)])-D/2)*col(b))
    K=image(t,r[:-1])
    check(all(b.contains_interior(x) for x,b in zip(K,r)),('K',ratio(K)))
    kr=ratio(K)
    for _ in range(4):K=image(t,K)
    out=dict(lo=lo,hi=hi,lip=ratio(lip),K=kr,gap=lower(gap),tail=tail,hp=min(lower(q['dhf'].v) for q in E))
    for label,s in [('left',l-w[-1]),('right',h-w[-1])]:
        b=K
        for _ in range(4):b=image(s,b)
        out[label]=face(w,v,r,b,s)
    if terminal:
        out['anchor']=anchor(w,v,r,l,h)
        # correction z'-v = -C F_V + (I-C F_z)(z'-v)
        rhs=f1-M*col(v)*t-M*col(K+[A(0)])
        bound=max((x.abs_upper()/(b.rad()-y.abs_upper())).upper() for x,b,y in zip(vec(rhs),r,lip))
        u=col([ball(b.rad()*bound) for b in r[:-1]])
        for _ in range(6):u=rhs+A1*u
        dv=vec(u)+[A(0)]
    J=[np.array([[x.v for x in row] for row in p['DP']]) for p in P]
    S,U=basis(J)
    prod=np.eye(2,dtype=object);dprod=prod*0;d=A(1);dd=A(0)
    for k,q in enumerate(E):
        change=lambda j:U[(k+1)%8]@j@S[k]
        X=matrix(q,local(v,3*k));Y=matrix(q,local(K+[A(0)],3*k))
        Z=J[k]+X*t+Y
        B=change(J[k])+change(X)*t+change(Y)
        if terminal:
            H=matrix(q,local(dv,3*k))
            dprod=(change(X)+change(H))@prod+B@dprod
            Zp=X+H
            dd=dd*det(Z)+d*(Zp[0,0]*Z[1,1]+Z[0,0]*Zp[1,1]-Zp[0,1]*Z[1,0]-Z[0,1]*Zp[1,0])
        prod=B@prod;d*=det(Z)
    qs=[1-prod.trace()+d,1+prod.trace()+d,1-d]
    out['jury']=list(map(lower,qs))
    check(qs[0]>0 and qs[2]>0 and (terminal or qs[1]>0),('jury',out['jury']))
    if terminal:
        dq=dprod.trace()+dd
        check(dq<0,('derivative',str(dq)))
        out['dq']=[lower(dq),float(dq.upper())]
    return out
def prepare(lo,hi,cache,extent=6):
    start=time.process_time()
    g=A(lo+hi)/(2*UNIT)
    a=np.sqrt((mid(g)-g3)/111.098022)
    v0=seed.direction(seed.p4,g3)
    guess=seed.p8+np.vstack([v0,-v0])*(a-seed.a4)
    try:
        z=seed.correct(guess,mid(g))[0]
        check(abs(seed.amp(z)-a)<.01*a,'wrong branch')
    except (ValueError,np.linalg.LinAlgError):
        constrained=seed.correct(guess,mid(g),a)[0]
        z=seed.correct(constrained,mid(g))[0]
        check(abs(seed.amp(z)-a)<.01*a,'amplitude seed failed')
    w=list(map(A,z.ravel()))+[g]
    n=16 if a<5e-5 else 14
    data=build(w,n)
    corr=vec(data[1]*data[2])
    if max(abs(mid(x)) for x in corr)>0.00015*(hi-lo)/UNIT/a:
        w=[(x-y).mid() for x,y in zip(w,corr)]+[g]
        data=build(w,n)
    v=data[-1]
    elapsed=time.process_time()-start
    radii=[(abs(x)+[1,1,20][i%3])*(hi-lo)/UNIT for i,x in enumerate(v)]
    if not cache or not all(b.contains(x+ball(s)) for b,x,s in zip(cache[0],w,radii)):
        W=[x+ball(s*extent) for x,s in zip(w,radii)]
        E=evaluate(W,False,11)
        tail=min(strike(q,W[3*k+2]) for k,q in enumerate(E))
        cache=(W,E,tail)
    return data,w,cache,elapsed


