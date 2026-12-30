"""Floating-point helpers using the same integrator without remainders."""
from maps import *
Z3=np.zeros(3)
@njit(cache=True)
def Pf(x,r,z,J):
    """J returns the two images followed by xx,xr,xz,rx,rr,rz."""
    o,c=core(np.array([x,r,z]),np.zeros(3),False,1,T1,M1,False,HF,KF)
    if c: J[:]=np.nan;return c
    J[0]=o[0,0,0];J[1]=o[1,0,0];J[2]=o[0,0,1];J[3]=o[0,0,2];J[4]=o[0,0,3];J[5]=o[1,0,1];J[6]=o[1,0,2];J[7]=o[1,0,3];return 0
@njit(cache=True)
def tuf(x,r,z):
    A=A_[0]+z*(A_[1]+z*A_[2]);H=H_[0]+z*(H_[1]+z*H_[2])
    f=F_[0]+z*(F_[1]+z*(F_[2]+z*(F_[3]+z*F_[4])));g=G_[0]+z*(G_[1]+z*(G_[2]+z*G_[3]));k=K_[0]+z*(K_[1]+z*K_[2])
    t=x-A;v=min(max(t,ILO),IHI);return t,r-H+f*v-g*v*v/(1+k*v)
R0=(.19,.32,.016,.109)
@njit(cache=True)
def mapgrid(xs,rs,z):
    o=np.empty((len(xs),len(rs),8))
    for i in range(len(xs)):
        for j in range(len(rs)): Pf(xs[i],rs[j],z,o[i,j])
    return o
