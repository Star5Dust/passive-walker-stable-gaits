"""Floating-point grid for A and B, including the boundary."""
from maps import *
import time
@njit(cache=True)
def scan(ts,us,zs):
    o=np.full((len(zs),len(ts),len(us),6),np.nan)
    for i in range(len(zs)):
        for j in range(len(ts)):
            for k in range(len(us)):
                q,c=core(np.array([ts[j],us[k],zs[i]]),np.zeros(3),True,1,T1,M1,False,HF,KF);a=q[0];b=q[1]
                o[i,j,k,0]=a[0,0];o[i,j,k,1]=b[0,0];o[i,j,k,2]=a[0,1];o[i,j,k,3]=a[0,2];o[i,j,k,4]=b[0,1];o[i,j,k,5]=b[0,2]
    return o
if __name__=="__main__":
    z0,z1=zof(.0165),zof(.028);zs=np.linspace(z0,z1,41);G=.018*(1.065+.095*zs)**3
    ts=np.linspace(ILO,IHI,111);us=np.linspace(-ee,ee,9)
    t0=time.time();o=scan(ts,us,zs);print('time',time.time()-t0,'nan',np.isnan(o).sum())
    def rep(n,m,t=ts,u=us):
        i=np.unravel_index(np.argmin(m),m.shape);print(f"{n:28s} min margin {m[i]:.4e}  at γ={G[i[0]]:.6f} t={t[i[1]]:.6f} u={u[i[2]] if len(i)>2 else 0:.6f}")
    T,U=o[...,0],o[...,1]
    print('T range',T.min(),T.max())
    rep('A T-ILO',T-ILO);rep('A IHI-T',IHI-T)
    rep('A -e-U(u=e)',(-ee-U[:,:,-1:]),u=us[-1:]);rep('A U(u=-e)-e',(U[:,:,:1]-ee),u=us[:1])
    at=np.abs(ts)[None,:,None];m=np.maximum(dd-np.abs(T),at-np.abs(T));rep('A max(d-|T|,|t|-|T|)',m)
    rep('A ratio 1-|T|/max(d,|t|)',1-np.abs(T)/np.maximum(dd,at))
    tL=np.linspace(-dd,dd,41);uL=us;o=scan(tL,uL,zs);T,U,Tt,Tu,Ut,Uu=[o[...,q] for q in range(6)]
    rep('B d-|T|',dd-np.abs(T),tL);rep('B 1-|Tt|-|Tu|/5',1-abs(Tt)-abs(Tu)/5,tL);rep('B -Uu-5|Ut|-1',-Uu-5*abs(Ut)-1,tL)
    det=Tt*Uu-Tu*Ut;rep('B det',det,tL);rep('B 1-det',1-det,tL)
    r=np.empty(T.shape)
    for i,z in enumerate(zs):
        for j,t in enumerate(tL):
            for k,u in enumerate(uL): r[i,j,k]=fromstrip(np.array([[t],[0.]]),np.array([[u],[0.]]),np.array([[z],[0.]]),0,np.zeros((1,3),np.int64))[1][0,0]
    rep('B .05-r',.05-r,tL)
    print('U_u on L',Uu.min(),Uu.max(),'det',det.min(),det.max())
