from pathlib import Path
src=Path(__file__).resolve().parents[1]/'snapshot/code'
import numpy as np,time
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from numpy.linalg import solve,eigvals,det
g3=.018160119563569219
g4=.018264811850481626
p4=np.load(src/'p4_crit.npy').reshape(-1,3)
p8=np.load(src/'p8_crit.npy').reshape(-1,3)
a4=(p8[0,0]-p8[4,0])/2
E=np.diag([1.,1.,0.])
def flow(z,g,dense=False):
    a,w,T=z.T
    y=np.array([a,w,2*a,(1-np.cos(2*a))*w])
    def fun(t,y):
        x,v,p,u=y.reshape(4,-1)
        s=np.sin(x-g)
        return (T*np.array([v,s,u,s+(v*v-np.cos(x-g))*np.sin(p)])).ravel()
    sol=solve_ivp(fun,(0.,1.),y.ravel(),method='DOP853',rtol=4e-14,atol=2e-15,dense_output=dense)
    if not sol.success:raise ValueError(sol.message)
    if dense:return sol.sol
    x,v,p,u=sol.y[:,-1].reshape(4,-1)
    return np.array([-x,v*np.cos(2*x),p-2*x]).T
def data(z,g):
    n=len(z)
    U=np.c_[z,np.full(n,g)][:,None,:]+1j*1e-18*np.eye(4)
    V=U.reshape(-1,4)
    R=flow(V[:,:3],V[:,3]).reshape(n,4,3)
    F=R[:,0,:].real-np.roll(z,-1,0)@E
    D=R.imag.transpose(0,2,1)*1e18
    B=np.zeros((3*n,3*n))
    M=np.eye(2);d=1.
    for i,A in enumerate(D):
        j=3*((i+1)%n)
        B[3*i:3*i+3,3*i:3*i+3]=A[:,:3]
        B[3*i:3*i+3,j:j+3]-=E
        P=A[:2,:2]-np.outer(A[:2,2],A[2,:2])/A[2,2]
        M=P@M;d*=det(P)
    return F.ravel(),B,D[:,:,3].ravel(),M.trace(),d,D
def amp(z):return (z[0,0]-z[len(z)//2,0])/2
def correct(z,g,a=None):
    n=z.size
    for it in range(10):
        F,B,G,tr,d,D=data(z,g)
        if max(abs(F))<4e-14 and (a is None or abs(amp(z)-a)<1e-15):return z,g,tr,d,D,max(abs(F))
        if a is None:v=solve(B,-F)
        else:
            c=np.zeros(n+1);c[0]=.5;c[n//2]=-.5
            v=solve(np.vstack([np.c_[B,G],c]),np.r_[-F,a-amp(z)])
            g+=v[-1]
        z=z+v[:n].reshape(-1,3)
        # floating-point guess only: reject runaway Newton steps instead of integrating them
        if not (np.all(np.isfinite(z)) and np.all(abs(z[:,:2])<1) and np.all((z[:,2]>2)&(z[:,2]<7))):raise ValueError(('seed left domain',g))
    raise ValueError((g,a,max(abs(F))))
def direction(z,g):
    B=data(z,g)[1];B[-3:,:3]+=2*E
    v=np.linalg.svd(B)[2][-1]
    return (v/v[0]).reshape(-1,3)
def bases_qr(DPf):
    """Alternative bases robust to multiplier collisions: S_0 = orthogonal factor of the real Schur form of the
    monodromy at the centre, S_{k+1} = orthogonal factor of the QR decomposition of DP_k S_k."""
    import scipy.linalg as sl
    n = len(DPf)
    M = np.eye(2)
    for k in range(n):
        M = DPf[k] @ M
    T, Z = sl.schur(M, output='real')
    S = [Z]
    for k in range(n - 1):
        Q, R = np.linalg.qr(DPf[k] @ S[-1])
        S.append(Q)
    return S
