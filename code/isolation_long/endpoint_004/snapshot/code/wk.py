"""Fast float stride map of the simplest walker (non-rigorous). RK8-free: order-20 Taylor? -> fixed RK4 fine step + Newton event.
Returns P(x), DP via variational equations. Convention (a): first h=0 with theta<0 (h increasing)."""
import numpy as np
from numba import njit, prange
@njit(cache=False)
def rhs(y,g,d):
    th,w,ph,ps=y[0],y[1],y[2],y[3]
    s=np.sin(th-g);c=np.cos(th-g);sp=np.sin(ph);cp=np.cos(ph)
    d[0]=w;d[1]=s;d[2]=ps;d[3]=s+w*w*sp-c*sp
    for k in range(4,y.size,4):   # columns of variation; last column optionally d/dg
        a,b,e,f=y[k],y[k+1],y[k+2],y[k+3]
        gg=1.0 if k==12 else 0.0
        d[k]=b; d[k+1]=c*(a-gg); d[k+2]=f
        d[k+3]=c*(a-gg)+2*w*sp*b+w*w*cp*e+s*(a-gg)*sp-c*cp*e
@njit(cache=False)
def rk(y,g,dt):
    n=y.size;k1=np.empty(n);k2=np.empty(n);k3=np.empty(n);k4=np.empty(n)
    rhs(y,g,k1);rhs(y+dt/2*k1,g,k2);rhs(y+dt/2*k2,g,k3);rhs(y+dt*k3,g,k4)
    return y+dt/6*(k1+2*k2+2*k3+k4)
@njit(cache=False)
def stride(x,g,var,dt=0.025):
    """x=(theta,thetadot). returns (ok, xnew, J(2x3 wrt th,w,g), T, hdot)"""
    n=16 if var else 4
    y=np.zeros(n); t0=x[0];w0=x[1];c2=np.cos(2*t0);s2=np.sin(2*t0)
    y[0]=t0;y[1]=w0;y[2]=2*t0;y[3]=(1-c2)*w0
    if var:
        y[4]=1;y[6]=2;y[7]=2*s2*w0
        y[9]=1;y[11]=1-c2
    J=np.zeros((2,3)); out=np.zeros(2); t=0.0; hold=y[2]-2*y[0]
    while t<8:
        z=rk(y,g,dt); h=z[2]-2*z[0]
        if t>0.5 and z[0]<0 and h>=0 and hold<0:
            # secant/newton for event
            s=dt*(-hold)/(h-hold)
            for _ in range(8):
                u=rk(y,g,s); hh=u[2]-2*u[0]; s-=hh/(u[3]-2*u[1])
            u=rk(y,g,s); th=u[0];w=u[1];c=np.cos(2*th);sn=np.sin(2*th)
            out[0]=-th;out[1]=c*w; hd=u[3]-2*u[1]
            if var:
                a=np.sin(th-g)
                for k in range(3):
                    v=u[4+4*k:8+4*k]; Tk=-(v[2]-2*v[0])/hd
                    dth=v[0]+w*Tk; dw=v[1]+a*Tk
                    J[0,k]=-dth; J[1,k]=c*dw-2*sn*w*dth
            return 1,out,J,t+s,hd
        if abs(z[0])>1.5: break
        hold=h;y=z;t+=dt
    return 0,out,J,t,0.0
@njit(cache=False)
def itn(x,g,n):
    """P^n with J (2x3)"""
    x=x.copy(); M=np.eye(2);G=np.zeros(2)
    for i in range(n):
        ok,x,J,T,h=stride(x,g,True)
        if not ok: return 0,x,M,G
        A=J[:,:2].copy(); G=A@G+J[:,2]; M=A@M
    return 1,x,M,G
def newton(x,g,n,it=30):
    x=np.array(x,float)
    for _ in range(it):
        ok,y,M,G=itn(x,g,n)
        if not ok: return None
        d=np.linalg.solve(M-np.eye(2),x-y); x=x+d
        if abs(d).max()<1e-13: break
    ok,y,M,G=itn(x,g,n)
    return x,M,G,abs(y-x).max()
@njit(cache=False,parallel=True)
def many(X,g,n):
    N=X.shape[0];O=np.empty((N,2));ok=np.zeros(N,np.int64)
    for i in prange(N):
        x=X[i].copy();o=1
        for k in range(n):
            o,x,J,T,h=stride(x,g,False)
            if not o:break
        O[i]=x;ok[i]=o
    return ok,O
