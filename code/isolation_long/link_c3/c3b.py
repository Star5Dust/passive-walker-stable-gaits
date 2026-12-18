# Arb certifies a continuous locally unique Q branch on [0.004,0.028] with 0<mu_s<1<mu_u.
import sys,time,json,os
sys.path.insert(0,os.getcwd())
import numpy as np, rig, wk
from flint import arb,arb_mat
TILT=[0.,0.];RF=2500.
def init_set(c0,A,r,gam,rg):
    thc,omc=arb(c0[0]),arb(c0[1]);Xi=rig.col([arb(0,r[0]),arb(0,r[1]),arb(0,rg)])
    At=arb_mat(3,3,[1,0,arb(TILT[0]),0,1,arb(TILT[1]),0,0,1]);dx=At*Xi
    th=thc+dx[0,0];om=omc+dx[1,0]
    def DE(t,w):return arb_mat(5,3,[1,0,0,0,1,0,2,0,0,2*(2*t).sin()*w,1-(2*t).cos(),0,0,0,1])
    y4=(1-(2*thc).cos())*omc;c=[thc,omc,2*thc,arb(y4.mid()),arb(gam)]
    V0=DE(th,om)*At;C=rig.midm(DE(thc,omc)*At);rho=V0-C;e=rho*Xi;e[3,0]=e[3,0]+(y4-c[3])
    return rig.Dset(c,C,arb_mat(5,5,[int(i==j) for i in range(5) for j in range(5)]),e,rho,Xi)
rig.init_set=init_set
def newton(q,g):
    for _ in range(12):
        ok,y,J,T,h=wk.stride(q,g,True);assert ok
        d=np.linalg.solve(J[:,:2]-np.eye(2),q-y);q=q+d
        if abs(d).max()<1e-14:break
    ok,y,J,T,h=wk.stride(q,g,True)
    return q,J,T,np.linalg.solve(np.eye(2)-J[:,:2],J[:,2])
def prove(g0,rg,q,floor=0):
    global TILT
    q,J,T,t=newton(q,g0);qa=newton(q+t*rg,g0+rg)[0];qb=newton(q-t*rg,g0-rg)[0]
    TILT=[float(v) for v in t]
    r=3*np.maximum(abs(qa-q-t*rg),abs(qb-q+t*rg))+RF*rg*rg+1e-9;r=np.maximum(r,floor)
    Td=lambda x,g:wk.stride(np.array(x),g,True)[3]
    e=1e-6;Tx=[abs(Td(q+e*v,g0)-Td(q-e*v,g0))/2/e for v in np.eye(2)];Tg=abs(Td(q+e*t,g0+e)-Td(q-e*t,g0-e))/2/e
    d0=1.3*(Tx@r+Tg*rg)+1e-8
    o=rig.stride(q,np.eye(2),r,g0,rg,T,d0)
    D=o['DP'];M=o['M'];Y=np.linalg.inv(J[:,:2]-np.eye(2))
    x3=arb(0,rg);R=[arb(0,r[0]),arb(0,r[1])]
    F=[arb(o['pc'][i])-arb(q[i])+(M[i,2]-arb(TILT[i]))*x3+o['err'][i] for i in range(2)]
    B=[[D[i,j]-int(i==j) for j in range(2)] for i in range(2)]
    K=[]
    for i in range(2):
        v=-sum(arb(Y[i,k])*F[k] for k in range(2))
        for j in range(2):v+=(int(i==j)-sum(arb(Y[i,k])*B[k][j] for k in range(2)))*R[j]
        K.append(v)
    if not all((abs(K[i])<R[i].rad()) is True or bool(abs(K[i])<arb(r[i])) for i in range(2)):raise rig.Fail('krawczyk %s %s'%(K,r))
    tr=D[0,0]+D[1,1];de=D[0,0]*D[1,1]-D[0,1]*D[1,0]
    if not (bool(de>0) and bool(tr-1-de>0)):raise rig.Fail('mult %s %s'%(tr,de))
    return dict(q=q,t=t,r=r,K=K,g0=g0,rg=rg,tr=tr,de=de)
def center(p,g,i):return arb(p['q'][i])+arb(float(p['t'][i]))*(arb(g)-arb(p['g0']))
def inbox(u,z,g):   # Check parameter membership and containment of the fixed point enclosure in the uniqueness box.
    return bool(abs(arb(g)-arb(u['g0']))<arb(u['rg'])) and all(bool(abs(arb(z['q'][i])+z['K'][i]-center(u,g,i))<arb(float(u['r'][i]))) for i in range(2))
def chunk(a):
    g,end=a;hi,lo_=g,end
    b28=None;q=seed(g);w=1e-6 if g<.02 else 1e-5;prev=first=None;n=f=0;mt=md=9.;t0=time.time()
    while g>end:
        lowg=max(end,g-w);g0=(g+lowg)/2;rg=max(g-g0,g0-lowg)*(1+1e-6)+1e-16
        try:
            p=prove(g0,rg,q);z=prove(g,0.,newton(q,g)[0])
            if not all(inbox(u,z,g) for u in ([p] if prev is None else [p,prev])):raise rig.Fail('link')
        except (rig.Fail,AssertionError) as e:
            f+=1;w/=2
            if w<1e-9:raise
            continue
        n+=1;mt=min(mt,float((p['tr']-1-p['de']).lower()));md=min(md,float(p['de'].lower()))
        if first is None:first=p
        if any(bool(abs(arb(v)-arb(p['g0']))<arb(p['rg'])) for v in ('0.028','0.004')):b28=p
        prev=p;q=p['q']-p['t']*rg;g=lowg;w*=1.15
    z=prove(end,0.,newton(q,end)[0]);assert inbox(prev,z,end)
    f_=lambda u:{k:(v if k!='K' else [(float(x.mid()),float(x.rad())*(1+1e-12)+abs(float(x.mid()))*1e-15) for x in v]) for k,v in u.items() if k in('q','t','r','g0','rg','K')}
    return dict(hi=hi,lo=lo_,n=n,fails=f,mt=mt,md=md,first=f_(first),last=f_(prev),b28=b28 and f_(b28),sec=time.time()-t0)
def seed(g):
    q=np.array([.279045,-.281323]);G=.028
    while G>g:
        n=max(g,G-1e-4);q=newton(q,n)[0];G=n
    return newton(q,g)[0]
if __name__=='__main__':
    from multiprocessing import Pool
    N=[.0280051,.024,.020,.017,.0145,.0125,.011,.0098,.0088,.0079,.0071,.0064,.0058,.0053,.0048,.0044,.003999]
    with Pool(12) as P:C=P.map(chunk,list(zip(N[:-1],N[1:])),chunksize=1)
    for c in C:print({k:c[k] for k in('hi','lo','n','fails','mt','md','sec')})
    for a,b in zip(C[:-1],C[1:]):   # Recompute shared endpoint boxes and compare directly with both neighbors.
        z=prove(a['lo'],0.,newton(seed(a['lo']),a['lo'])[0]);assert inbox(a['last'],z,a['lo']) and inbox(b['first'],z,a['lo'])
    assert bool(arb('0.028005')<arb(N[0])) and bool(arb('0.004')>arb(N[-1]))
    # Identify the endpoints with N1 at 0.028 and the local Q box at 0.004.
    def endpoint(name,u):   # Prove existence at the exact decimal parameter and inclusion in the uniqueness box.
        g=arb(name);z=prove(float(name),1e-15,seed(float(name)))
        assert bool(abs(g-arb(z['g0']))<arb(z['rg'])) and bool(abs(g-arb(u['g0']))<arb(u['rg']))
        X=[arb(z['q'][i])+arb(float(z['t'][i]))*(g-arb(z['g0']))+z['K'][i] for i in range(2)]
        assert all(bool(abs(X[i]-center(u,g,i))<arb(float(u['r'][i]))) for i in range(2)),'not on branch'
        return X
    H=json.load(open('hsets_g028.json'))['1'];A=[[arb(v) for v in w] for w in H['A']]
    X=endpoint('0.028',C[0]['b28'])
    u=X[0]-arb(H['zr'][0]);v=X[0]+X[1]-arb(H['zr'][1]);D=A[0][0]*A[1][1]-A[0][1]*A[1][0]
    al=(A[1][1]*u-A[0][1]*v)/D;be=(A[0][0]*v-A[1][0]*u)/D
    assert all(bool(x>arb(e[0])) and bool(x<arb(e[1])) for x,e in((al,H['al']),(be,H['be'])));print('in N1',al,be)
    X=endpoint('0.004',C[-1]['b28'])
    g=arb('0.004');s=(g/arb('0.018')).root(3);x=X[0]/s;r=(X[1]**2/2+(X[0]-g).cos()-1)/X[0]**2
    assert bool(abs(x-arb('0.24562770499078762'))<arb('1.98e-8')) and bool(abs(r-arb('0.09702651585030055'))<arb('1.98e-8'));print('in Q box at 0.004',x,r)
    print('C3 PROVED on [0.004,0.028005]: slabs',sum(c['n'] for c in C),'min(tr-1-det)',min(c['mt'] for c in C),'min det',min(c['md'] for c in C))
