"""Contact conventions: elementary and floating-point checks for paper/sec2_contact.tex.
Part A (interval, python-flint): the short-period solution at gamma=0.009 (enclosure quoted from the second
  manuscript, Theorem 5) lies in the interior of R.
Part B (stored certificates): lower bound of b=-theta(T) in the Taylor models covering R x [0.004,0.028].
Part C (floating point, NOT a proof): zeros of h within one step at P1 and Q for several slopes.
Part D (floating point, NOT a proof): the same on a 27 x 20 grid of R, five slopes.
Run from the project folder:  python -B checks/contact_check.py      (about 45 seconds)"""
import numpy as np, sys
from flint import arb
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
g=arb('0.009');th=arb('0.1939373698101818','9e-17');w=arb('-0.2038669274420069','1e-16')
s=(g/arb('0.018'))**(arb(1)/3)
x=th/s;r=(w*w/2+(th-g).cos()-1)/th**2
assert x>arb('0.19') and x<arb('0.32') and r>arb('0.016') and r<arb('0.109')
print('A  gamma=0.009 short-period point: x',x,' r',r,' -> interior of R')
for f in ['c2','ext_c2']:
    d=np.load('logs/%s.npz'%f);p=d['p'][:,0];k=d['keys']
    m=35   # coefficients, then one norm per degree, then the remainder
    assert np.isfinite(p).all() and (p[:,m:]>=0).all()
    print('B ',f,'blocks',len(p),'b lower',np.min(p[:,0]-p[:,m+1:].sum(1)),'min h-slope (scaled)',d['stats'][:,1].min())
def rhs(t,y,g):
    a,b,c,e=y;S=np.sin(a-g);C=np.cos(a-g);return [b,S,e,S+(b*b-C)*np.sin(c)]
def step(z,g):
    a,b=z;y0=[a,b,2*a,(1-np.cos(2*a))*b]
    ev=lambda t,y,g:y[2]-2*y[0]
    up=lambda t,y,g:y[2]-2*y[0]
    up.direction=1;up.terminal=True
    ev2=lambda t,y,g:y[2]
    y0=solve_ivp(rhs,(0,.05),y0,args=(g,),rtol=1e-12,atol=1e-13).y[:,-1]   # h(0)=0, h'(0)>0: skip the start
    S=solve_ivp(rhs,(.05,12),y0,args=(g,),rtol=1e-12,atol=1e-13,events=[ev,up,ev2])
    T=S.t_events[1][0];Y=S.y_events[1][0]
    z=[(t,v) for t,v in zip(S.t_events[0],S.y_events[0]) if 1e-3<t<T-1e-6]
    return np.array([-Y[0],np.cos(2*Y[0])*Y[1]]),T,Y,z,S.t_events[2]
def xr(q,g):
    s=(g/.018)**(1/3);a=s*q[0];return [a,-np.sqrt(2*(q[1]*a*a+1-np.cos(a-g)))]
def inv(z,g):return z[0]/(g/.018)**(1/3),(z[1]**2/2+np.cos(z[0]-g)-1)/z[0]**2
P=xr([.25324,.04431],.004);Q=xr([.245628,.0970265],.004)
print('C  gamma | gait | x r | down-crossing t1, theta(t1) | zero of phi | T, theta(T) | conventions')
for g in [.004,.006,.009,.012,.0165,.0186,.019,.0225,.025,.028]:
    for n in 'PQ':
        z=P if n=='P' else Q
        if g>.004:
            c=(g/gl)**(1/3);z=[z[0]*c,z[1]*c]
        z=fsolve(lambda u:step(u,g)[0]-u,z,xtol=1e-12)
        if n=='P':P=z
        else:Q=z
        new,T,Y,d,f=step(z,g);assert len(d)==1 and abs(new-z).max()<1e-8
        print('  %.4f %s  %.5f %.5f | %.4f %+.5f | %s | %.4f %+.4f | %s'%(g,n,*inv(z,g),d[0][0],d[0][1][0],np.round(f,4),T,Y[0],'agree' if d[0][1][0]>=0 else 'DIFFER'))
    gl=g
print('D  gamma | over a 27x20 grid of R: range of theta(t1), range of theta(T), fraction with theta(t1)<0, max |phi|, max |h|')
for g in [.004,.009,.0165,.0225,.028]:
    A=[];mp=mh=0
    for x in np.linspace(.19,.32,27):
        for r in np.linspace(.016,.109,20):
            z=xr([x,r],g);new,T,Y,d,f=step(z,g);assert len(d)==1 and len(f)==1
            A.append((d[0][1][0],Y[0]))
            S=solve_ivp(rhs,(0,T),[z[0],z[1],2*z[0],(1-np.cos(2*z[0]))*z[1]],args=(g,),max_step=.05)
            mp=max(mp,abs(S.y[2]).max());mh=max(mh,abs(S.y[2]-2*S.y[0]).max())
    A=np.array(A)
    print('  %.4f  [%+.4f,%+.4f]  [%+.4f,%+.4f]  %.2f  %.3f %.3f'%(g,A[:,0].min(),A[:,0].max(),A[:,1].min(),A[:,1].max(),(A[:,0]<0).mean(),mp,mh))
