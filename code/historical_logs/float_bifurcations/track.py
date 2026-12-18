import numpy as np,time
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from numpy.linalg import solve,eigvals,det
g3=.018160119563569219
g4=.018264811850481626
p4=np.load('p4_crit.npy').reshape(-1,3)
p8=np.load('p8_crit.npy').reshape(-1,3)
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
    assert sol.success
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
    raise ValueError((g,a,max(abs(F))))
def direction(z,g):
    B=data(z,g)[1];B[-3:,:3]+=2*E
    v=np.linalg.svd(B)[2][-1]
    return (v/v[0]).reshape(-1,3)
def margins(z,g):
    sol=flow(z,g,True)
    y=sol(np.linspace(0,1,401)).reshape(4,len(z),-1)
    x,v,p,u=y;h=p-2*x
    assert np.all((np.diff(np.sign(h[:,1:-1]))!=0).sum(axis=1)==1)
    j=(h[:,1:-1]<0).argmax(axis=1)+1
    assert np.all(h[:,1]>0) and np.all(h[:,-2]<0)
    return min(np.linalg.norm(z[:4,:2]-z[4:,:2],axis=1)),min(-x[:,-1]),min(u[:,-1]-2*v[:,-1]),min(x[np.arange(len(z)),j])
def flip(z,g,step):
    v=direction(z,g)
    base=np.vstack([z,z]);w=np.vstack([v,-v])
    def test(a,ret=False):
        r=correct(base+a*w,g,a)
        if ret:return r[:2]
        return 1+r[2]+r[3]
    for i in range(1,21):
        if test(i*step)<0:
            a=brentq(test,max(.1,i-1)*step,i*step,xtol=2e-12)
            return test(a,True)
    raise ValueError('no flip')
if __name__=='__main__':
    t=time.perf_counter()
    v=direction(p4,g3)
    rows=[];zs=[]
    for rev in (False,True):
        z,g=(p8,g4) if rev else (np.vstack([p4,p4]),g3)
        olda=amp(z);s=np.vstack([v,-v])
        for a in np.linspace(a4/64,a4,64)[::(-1 if rev else 1)]:
            y,b,tr,d,D,res=correct(z+(a-olda)*s,g,a)
            if a!=olda:s=(y-z)/(a-olda)
            z,g,olda=y,b,a
            if rev:
                k=round(64*a/a4)-1
                rows[k].extend([abs(rows[k][1]-g),np.max(abs(z-zs[k]))])
            else:
                zs.append(z);rows.append([a,g,tr,d,tr*tr-4*d,res,*margins(z,g)])
    R=np.array(rows)
    np.savetxt('../logs/path.csv',R,delimiter=',',header='a,g,tr,det,disc,res,p4gap,negtheta,hprime,midtheta,dg,dz')
    print('min',R.min(0),'max',R.max(0),'endpoint',np.max(abs(zs[-1]-p8)),'min dg',min(np.diff(R[:,1])))
    def at(a):
        k=np.argmin(abs(R[:,0]-a))
        return correct(zs[k],R[k,1],a)
    for sign in [1,0,-1]:
        def test(a):
            r=at(a);return r[2]-sign*2*np.sqrt(r[3])
        a=brentq(test,.55*a4,.85*a4,xtol=1e-14)
        print('collision/center',sign,a,at(a)[1:4])
        if sign==0:np.save('middle.npy',np.r_[at(a)[0].ravel(),at(a)[1]])
    for k in (7,62):np.save('s%d.npy'%k,np.r_[zs[k].ravel(),R[k,1]])
    for i in [31,55]:
        a,g=R[i,:2];z=correct(p8+np.vstack([v,-v])*(a-a4),g,a)
        np.save('s%d.npy'%i,np.r_[z[0].ravel(),z[1]])
    print('seconds',time.perf_counter()-t,time.process_time())
    z,g=p8,g4;gs=[g3,g4]
    for step in (5e-5,2e-5):
        z,g=flip(z,g,step);gs.append(g)
        print(len(z),g,amp(z),(gs[-2]-gs[-3])/(g-gs[-2]),data(z,g)[3:5],max(abs(data(z,g)[0])),time.perf_counter()-t,time.process_time())


