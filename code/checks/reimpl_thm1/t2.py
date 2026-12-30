"""Soundness check: floating-point values at random points in random boxes must lie in the enclosures."""
from cellmap import *
import time
rng=np.random.default_rng(5);viol=0;tot=0;fail=0;tc=0
for it in range(300):
    L=2.**-rng.integers(5,10);wx=.065*L;wr=.0465*L;wz=rng.choice([.01,.03,.06]);x=rng.uniform(.19+wx,.32-wx);r=rng.uniform(.016+wr,.109-wr);z=rng.uniform(-.98+wz,.98-wz)
    D=int(rng.integers(2,4));J=np.empty(18)
    t=time.perf_counter();ok=cell(x,r,z,wx,wr,wz,D,(T2,T3)[D-2],(M2,M3)[D-2],J);tc+=time.perf_counter()-t
    if not ok: fail+=1;continue
    for k in range(12):
        s=rng.choice([-1,1],3) if k<8 else rng.uniform(-1,1,3)
        K=np.empty(8);p=(x+s[0]*wx,r+s[1]*wr,z+s[2]*wz);Pf(*p,K);tu=tuf(K[0],K[1],p[2]);det=K[2]*K[6]-K[3]*K[5]
        lin=[K[0]-J[0]-J[2]*s[0]*wx-J[3]*s[1]*wr,K[1]-J[1]-J[4]*s[0]*wx-J[5]*s[1]*wr]
        c=[J[14]-1e-10<=K[0]<=J[15]+1e-10,J[16]-1e-10<=K[1]<=J[17]+1e-10,abs(lin[0])<=J[6]+1e-10,abs(lin[1])<=J[7]+1e-10,J[8]-1e-8<=det<=J[9]+1e-8,J[10]-1e-10<=tu[0]<=J[11]+1e-10,J[12]-1e-10<=tu[1]<=J[13]+1e-10]
        tot+=len(c)
        if not all(c): viol+=c.count(False);print('VIOL',it,k,c,p,J)
print('tests',tot,'violations',viol,'boxes without an enclosure',fail,'mean time',tc/300)
for n,wz in ((32,.03),(64,.03),(128,.03),(64,.06)):
    for D in (2,3):
        xs=np.linspace(.2,.31,12);rs=np.linspace(.017,.108,12);C=np.array([(a,b) for a in xs for b in rs]);t=time.perf_counter();o=cells(C,.065/n,.0465/n,.3,wz,D,(T2,T3)[D-2],(M2,M3)[D-2]);t=time.perf_counter()-t
        print(n,wz,D,'fail',np.isnan(o[:,0]).mean(),'rem med/max',np.nanmedian(o[:,6:8],0),np.nanmax(o[:,6:8],0),'lin',np.nanmedian(abs(o[:,5]))*.0465/n,t/144)
