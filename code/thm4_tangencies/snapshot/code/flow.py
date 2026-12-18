import os,sys,time
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
sys.path.insert(0,'snapshot/p4code')
import numpy as np
import pw_rig as r,pw2 as q
from jets import Jet2
from flint import arb as A,arb_mat as M,ctx
ctx.prec=106
r.N=18
q.N=12
Z=A(0)
def data(n):
    d=np.load('snapshot/logs/fold%d.npz'%n)
    return [[A(float(t)) for t in row] for row in d['x']],A(float(d['g'])),int(d['k'])//2
def jet(x,g,wide):
    h=A(1)/8
    if wide=='events':
        y=r.init_state(*x,False);m=1
        prior=lambda y,g,h:r.apriori(y,g,h,False)
        coeff=lambda y,g,n:r.taylor_coeffs(y,g,n,False)
        N=q.N
    elif wide:
        y=q.init_jets(*x); m=10
        prior=q.apriori; coeff=q.taylor_coeffs; N=q.N
    else:
        y=r.init_state(*x,True,True); m=1
        prior=lambda y,g,h:r.apriori(y,g,h,True)
        coeff=lambda y,g,n:r.taylor_coeffs(y,g,n,True)
        N=r.N
    def evalp(i,s):
        v=R[i][N+1]
        for c in C[i][N::-1]:v=v*s+c
        return v
    def height(s):return evalp(2*m,s)-2*evalp(0,s)
    phase=0; margins=[A(10)]*7
    def rec(i,v):
        assert v>0,(step,i,v)
        margins[i]=margins[i].min(v.lower())
    for step in range(48):
        try:B=prior(y,g,h)
        except RuntimeError:B=inflate(y,g,h,wide)
        C=coeff(y,g,N);R=coeff(B,g,N)
        # classify time cells; a root may straddle cell edges
        for l in range(64):
            a=h*l/64;b=a+h/64;s=a.union(b)
            H=height(s);D=evalp(3*m,s)-2*evalp(m,s)
            if phase==0:
                if H>0:phase=1
                else:rec(0,D)
            if phase==1:
                if H>0:rec(1,H)
                else:phase=2
            if phase==2:
                if H<0:phase=3
                else:rec(2,-D);rec(3,evalp(0,s))
            if phase==3:
                if H<0:rec(5,-H);continue
                phase=4
            if phase==4:
                rec(4,D);rec(6,-evalp(0,s))
        if phase==4 and height(h)>0:
            if wide=='events':return margins
            # use this polynomial on [-h,h] if root straddles left endpoint
            lo=Z
            if not height(Z)<0:
                lo=-h
                B=inflate(y,g,-h,wide)
                Rneg=coeff(B,g,N)
                R=[[u.union(v) for u,v in zip(row,col)] for row,col in zip(R,Rneg)]
            assert height(lo)<0 and height(h)>0
            s=lo.union(h)
            for _ in range(10):
                D=evalp(3*m,s)-2*evalp(m,s)
                assert D>0
                t=s.mid()
                s=s.intersection(t-height(t)/D)
            break
        y=[evalp(i,h) for i in range(len(y))]
    else:raise ValueError
    Y=[evalp(i,s) for i in range(len(y))]
    if not wide:
        Y=sum(([Y[i],Y[i+4],Y[i+8],Y[i+12]]+[Z]*6 for i in range(4)),[])
    J=[Jet2.unflat(Y[i:i+10],3) for i in range(0,40,10)]
    F=q.f_jets(J,q.gamma_jet(g,Z,A(1)))
    th,w,p,v=[j.v for j in J]
    Ft=[F[1].v,(th-g).cos()*w,F[3].v,(th-g).cos()*w+(2*w*F[1].v+(th-g).sin()*w)*p.sin()+(w*w-(th-g).cos())*p.cos()*v]
    def lift(j,f,ft,T):
        return Jet2(j.v,[j.d[i]+f.v*T.d[i] for i in range(3)],[j.hess(i,k)+f.d[i]*T.d[k]+f.d[k]*T.d[i]+ft*T.d[i]*T.d[k]+f.v*T.hess(i,k) for i,k in j._pairs()],3)
    D=v-2*w
    T=Jet2(Z,[-u/D for u in (J[2]-2*J[0]).d],[Z]*6,3)
    T.s=[-u/D for u in lift(J[2]-2*J[0],F[2]-2*F[0],Ft[2]-2*Ft[0],T).s]
    a,b=[lift(J[i],F[i],Ft[i],T) for i in range(2)]
    out=[-a,(2*a).cos()*b]
    if not wide:
        for j in out:j.s=None
    return out,margins
def inflate(y,g,h,wide):
    F=(lambda u:q.rhs_point(u,g)) if wide else (lambda u:r.rhs_point(u,g,True))
    if wide=='events':F=lambda u:r.rhs_point(u,g,False)
    t=Z.union(h)
    B=y
    for _ in range(80):
        new=[u+t*v for u,v in zip(y,F(B))]
        if all(b.contains_interior(v) for b,v in zip(B,new)):return B
        B=[v+A(0,0.2*float(v.rad())+1e-14) for v in new]
    raise ValueError('prior')

