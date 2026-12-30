"""Method B: SciPy DOP853. Method C: mpmath Taylor (40 digits, order 40). Each solves the four-point shooting problem again from the orbit of A rounded to 3 decimals; then membership in W is tested."""
import numpy as np, json, time
from scipy.integrate import solve_ivp
from mpmath import mp, mpf
import mpmath as mm
mp.dps=40
t00=time.time()
A=np.array(json.load(open('orbits_A.json'))[0]); W0=np.round(A,3)
# ---------- B ----------
g=0.028; s=(g/0.018)**(1/3)
def rhs(t,y):
    S=np.sin(y[0]-g); return [y[1],S,y[3],S+(y[1]**2-np.cos(y[0]-g))*np.sin(y[2])]
kw=dict(method='DOP853',rtol=3e-14,atol=1e-16)
def stepB(p,full=False):
    th=s*p[0]; v=-np.sqrt(2*(p[1]*th*th+1-np.cos(th-g))); y0=[th,v,2*th,(1-np.cos(2*th))*v]
    ev=lambda t,y:y[2]-2*y[0]
    up=lambda t,y:y[2]-2*y[0]+(1e-300 if t==0 else 0); up.terminal=True; up.direction=1
    ex=lambda t,y:y[3]-2*y[1]
    so=solve_ivp(rhs,(0,10),y0,events=[ev,up,ex],**kw)
    tz=[t for t in so.t_events[0] if t>1e-6]
    Z=[]
    for t in tz:   # do not rely on dense output: integrate to t, then apply Newton to h
        y=solve_ivp(rhs,(0,t),y0,**kw).y[:,-1]
        for _ in range(3):
            dt=-(y[2]-2*y[0])/(y[3]-2*y[1])
            if abs(dt)<1e-16: break
            y=solve_ivp(rhs,(0,dt),y,**kw).y[:,-1]; t+=dt
        Z.append((t,y[3]-2*y[1],y[0],y[1]))
    T,d,tt,om=Z[-1]; assert d>0
    b=-tt; o=np.cos(2*tt)*om; out=np.array([b/s,(o*o/2+np.cos(b-g)-1)/b**2])
    return (out,Z,[(t,y[2]-2*y[0]) for t,y in zip(so.t_events[2],so.y_events[2])]) if full else out
W=W0.copy()
for it in range(8):
    f=np.concatenate([stepB(W[i])-W[(i+1)%4] for i in range(4)]); print('B it',it,abs(f).max(),flush=True)
    if abs(f).max()<2e-15 or it==7: break
    J=np.zeros((8,8)); e=1e-5
    for i in range(4):
        j=(i+1)%4; J[2*i,2*j]-=1; J[2*i+1,2*j+1]-=1
        for k in range(2):
            q=np.eye(2)[k]*e; J[2*i:2*i+2,2*i+k]+=(stepB(W[i]+q)-stepB(W[i]-q))/(2*e)
    W=W-np.linalg.solve(J,f).reshape(4,2)
WB=W; resB=abs(f).max(); infoB=[stepB(p,True) for p in WB]
print('B time',time.time()-t00,flush=True)
# ---------- C ----------
G=mpf('0.028'); Sg=mm.cbrt(G/mpf('0.018')); N=40; H=mpf(1)/8
def conv(a,b,k): return mm.fdot(a[:k+1],b[k::-1])
def coef(y):
    th=[y[0],y[1]];ph=[y[2],y[3]];S=[mm.sin(y[0]-G)];C=[mm.cos(y[0]-G)];sp=[mm.sin(y[2])];cp=[mm.cos(y[2])];w=[];dt=[y[1]];dp=[y[3]]
    for k in range(N):
        if k:
            S.append(conv(dt,C,k-1)/k);C.append(-conv(dt,S,k-1)/k)
            sp.append(conv(dp,cp,k-1)/k);cp.append(-conv(dp,sp,k-1)/k)
        w.append(conv(dt,dt,k)-C[k]); a=S[k];b=a+conv(w,sp,k)
        th.append(a/((k+1)*(k+2)));ph.append(b/((k+1)*(k+2)));dt.append(a/(k+1));dp.append(b/(k+1))
    return th,ph
def pv(a,t): return mm.polyval(a[::-1],t,derivative=1)
def stepC(p,full=False):
    th=Sg*p[0];v=-mm.sqrt(2*(p[1]*th*th+1-mm.cos(th-G)));y=[th,v,2*th,(1-mm.cos(2*th))*v];t=mpf(0);Z=[];sg=1
    while t<10:
        a,b=coef(y);h=[q-2*r for q,r in zip(b,a)]
        for j in range(1,5):
            z=H*j/4;val=pv(h,z)[0]
            if (val>0)!=(sg>0):
                m=z-H/8
                for _ in range(12):
                    f,d=pv(h,m);dm=f/d;m-=dm
                    if abs(dm)<mpf(10)**-36: break
                assert z-H/4<=m<=z
                f,d=pv(h,m);tt,om=pv(a,m);Z.append((t+m,d,tt,om));sg=-sg
                if d>0:
                    b_=-tt;o=mm.cos(2*tt)*om;out=[b_/Sg,(o*o/2+mm.cos(b_-G)-1)/b_**2]
                    rf=(mm.cos(2*b_)**2*(p[1]*th*th+1-mm.cos(b_+G))+mm.cos(b_-G)-1)/b_**2
                    return (out,Z,rf-out[1]) if full else out
        y=[*pv(a,H),*pv(b,H)];t+=H
W=[[mpf(float(q)) for q in p] for p in W0]
for it in range(9):
    f=[];O=[stepC(p) for p in W]
    for i in range(4): f+=[O[i][k]-W[(i+1)%4][k] for k in range(2)]
    n=max(abs(q) for q in f);print('C it',it,mm.nstr(n,5),flush=True);resC=n
    if n<mpf(10)**-32: break
    J=mm.zeros(8);e=mpf(10)**-12
    for i in range(4):
        j=(i+1)%4;J[2*i,2*j]-=1;J[2*i+1,2*j+1]-=1
        for k in range(2):
            p=list(W[i]);p[k]+=e;q=list(W[i]);q[k]-=e;a=stepC(p);b=stepC(q)
            for l in range(2): J[2*i+l,2*i+k]+=(a[l]-b[l])/(2*e)
    d=mm.lu_solve(J,mm.matrix(f)); W=[[W[i][k]-d[2*i+k] for k in range(2)] for i in range(4)]
WC=W;infoC=[stepC(p,True) for p in WC];print('C time',time.time()-t00)
# ---------- zeros found by A ----------
from taylor_search import step
za=np.zeros((8,3));ZA=[]
for p in A: n=step(p[0],p[1],g,s,24,.1,za)[3];ZA.append(za[:n].copy())
print('res B %.2e  C %s'%(resB,mm.nstr(resC,3)))
WCf=np.array([[float(q) for q in p] for p in WC])
print('max|A-C| %.2e max|B-C| %.2e max|A-B| %.2e'%(abs(A-WCf).max(),abs(WB-WCf).max(),abs(A-WB).max()))
for i in range(4):
    print('--- w%d'%i,'x',mm.nstr(WC[i][0],20),'r',mm.nstr(WC[i][1],20),'formula-reset',mm.nstr(infoC[i][2],3))
    print('  h extrema (B)',[(round(float(t),6),float(h)) for t,h in infoB[i][2]])
    for k,(t,d,tt,om) in enumerate(infoC[i][1]):
        a=ZA[i][k];b=infoB[i][1][k]
        print('  zero t',mm.nstr(t,18),"h'",mm.nstr(d,10),'theta',mm.nstr(tt,18),'thetadot',mm.nstr(om,10),'| t A-C %.1e B-C %.1e | theta A-C %.1e B-C %.1e A-B %.1e'%(a[0]-float(t),b[0]-float(t),a[2]-float(tt),b[2]-float(tt),a[2]-b[2]))
    assert len(infoB[i][1])==len(infoC[i][1])==len(ZA[i])
# ---------- W ----------
sh=(Sg-mpf('1.065'))/mpf('0.095');P=lambda *c:mm.polyval([mpf(q) for q in c][::-1],sh)
xb=P('0.2507425','-0.0006493','-0.0000267');rb=P('0.04024655','-0.0010749','-0.0000474')
e1=P('0.54747','-0.06766','0.01353','-0.00742','0.00352');e2=P('10.45','-3.45','1.55','-0.55');e3=P('24','-6.5','2.5')
Im,Ip,ee,rs=mpf('-0.0045'),mpf('0.023'),mpf('0.00032'),mpf('0.05')
def tu(p):
    t=p[0]-xb;v=min(max(t,Im),Ip);return t,p[1]-rb+e1*v-e2*v*v/(1+e3*v)
TU=[tu(p) for p in WC]
def eps(i):
    t,u=TU[i]
    if abs(u)>ee: return int(mm.sign(u)),'rule1'
    if not(Im<t<Ip): return 0,'rule2'
    for m in range(1,4):
        if abs(TU[(i+m)%4][1])>ee: return (-1)**m*int(mm.sign(TU[(i+m)%4][1])),'rule3 m=%d'%m
    return 0,'rule3 none'
print('s',mm.nstr(Sg,17),'shat',mm.nstr(sh,17))
for i in range(4):
    p=WC[i];inR=.19<p[0]<.32 and .016<p[1]<.109;en=eps((i+1)%4)
    print('w%d'%i,'t',mm.nstr(TU[i][0],12),'u',mm.nstr(TU[i][1],12),'u/e',mm.nstr(TU[i][1]/ee,8),'eps',eps(i),'| intR',bool(inR),'r<r*',bool(p[1]<rs),'eps(Pw)',en,'=> inW',bool(inR and (p[1]<rs or en[0]==-1)))
print('total',time.time()-t00)
