"""Check P with SciPy DOP853 (rtol 1e-13) and recompute the tightest strip-edge points."""
from fl import *
from scipy.integrate import solve_ivp
def ref(x,r,g):
    s=(g/.018)**(1/3);th=x*s;om=-np.sqrt(2*(r*th*th+1-np.cos(th-g)))
    f=lambda t,y:[y[1],np.sin(y[0]-g),y[3],np.sin(y[0]-g)+y[1]**2*np.sin(y[2])-np.cos(y[0]-g)*np.sin(y[2])]
    ev=lambda t,y:y[2]-2*y[0]
    ev.direction=1;ev.terminal=False
    q=solve_ivp(f,(0,9),[th,om,2*th,(1-np.cos(2*th))*om],events=ev,rtol=1e-13,atol=1e-15,method='DOP853',max_step=.05)
    i=[i for i,t in enumerate(q.t_events[0]) if t>1e-3][0];y=q.y_events[0][i];a=-y[0];w=np.cos(2*y[0])*y[1]
    return a/s,(w*w/2+np.cos(a-g)-1)/a**2
rng=np.random.default_rng(11);m=0;J=np.empty(8)
for _ in range(150):
    x,r,g=rng.uniform([.19,.016,.0165],[.32,.109,.028]);c=Pf(x,r,zof(g),J);q=ref(x,r,g);m=max(m,abs(J[0]-q[0]),abs(J[1]-q[1]),c)
print('150 points, maximum difference',m)
for g,t,u in ((.0165,-.0045,ee),(.0165,-.0045,-ee),(.0165,.023,ee),(.028,.023,ee),(.028,-.0045,-ee)):
    z=zof(g);v=lambda q:q[0,0];a,b=fromstrip(np.array([[t],[0.]]),np.array([[u],[0.]]),np.array([[z],[0.]]),0,np.zeros((1,3),np.int64))
    q=ref(v(a),v(b),g);print(g,t,u,'-> (T,U)=',tuf(q[0],q[1],z),'U edge margin',-np.sign(u)*tuf(q[0],q[1],z)[1]-ee)
