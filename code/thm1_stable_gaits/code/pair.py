from d5 import *
from flint import arb_mat
t=time.time()
A=np.array([.25792274,.034996009]);B=np.array([.24362133,.050959986]);p=np.array([.25135629,.04125944])
d=np.load('logs/start.npz');Z=d['Z']
dist=np.max(abs(Z[:,None,:]-[A,B,p])+d['w'],axis=2)
if not np.isfinite(dist).all():raise ArithmeticError()
print('grid',dist.min(1).max())
if not dist.min(1).max()<7e-6:raise ArithmeticError()
def evaluate(c,r):
 z=np.r_[c,s];w=np.array([.00035,.00035,.0001])
 _,X,R,*_=run(z,w)
 H=boxeval(np.array([X,R]),z,np.array([r,r,1e-15]),z,w)
 if not (np.isfinite(H).all() and max(norm(X),norm(R))<1):raise ArithmeticError()
 return arb_mat(2,2,[arb(a,b) for a,b in H[:,1:].reshape(-1,2)]),H[:,0]
def mag(M):
 rows=[sum(abs(M[i,j]) for j in range(2)).upper() for i in range(2)]
 if not all(x.is_finite() for x in rows):raise ArithmeticError()
 return max(rows)
F,_=evaluate(A,1e-5);G,_=evaluate(B,6e-5)
_,a=evaluate(A,0.);_,b=evaluate(B,0.)
ea=np.max(abs(a[:,0]-B)+a[:,1])+1e-12;eb=np.max(abs(b[:,0]-A)+b[:,1])+1e-12
M=G*F;D=mag(M*M);e=mag(G)*ea+eb
print('F,G,M,M4,res',mag(F),mag(G),mag(M),D,ea,eb,e)
# norm max(|d|,1.5|M0 d|), M0=M midpoint
T=arb_mat(2,2,[M[i,j].mid() for i in range(2) for j in range(2)])
q=max((arb(2)/3+mag(M-T)).upper(),(1.5*mag(T*M)).upper())
if not (np.isfinite([ea,eb]).all() and q.is_finite() and e.is_finite()):raise ArithmeticError()
print('q',q,'res',e*max(arb(1),1.5*mag(T)))
if not (q<.707 and e*max(arb(1),1.5*mag(T))<1e-6 and mag(F)*1e-5+ea<6e-5 and D<1 and mag(G)*7e-6+eb<.001):raise ArithmeticError()
# B has r>.05, verify u(PB)<-eps over B
_,y=evaluate(B,6e-5);a0,h,f,g,kappa=chart(s);v=y[0,0]-a0
U=y[1,0]+y[1,1]-h+f*v-g*v*v/(1+kappa*v)+.9*y[0,1]+1e-9
if not np.isfinite([v,U]).all():raise ArithmeticError()
print('u',U,'time',time.time()-t)
if not (U< -eps and abs(v)+y[0,1]<.02 and v>y[0,1]):raise ArithmeticError()
_,y=evaluate(p,7e-6)
a0,h,f,g,kappa=chart(s)
print('p offsets',p-[a0,h], 'image',y)
if not (np.max(abs(p-[a0,h]))<1e-6 and np.max(abs(y[:,0]-p)+y[:,1])<.001):raise ArithmeticError()
# containments used in the written proof, checked in exact-radius form
def band(z,w):
 t=z[0]-a0;v=abs(t)+w
 return v,abs(z[1]-h+f*t-g*t*t/(1+kappa*t))+1.9*w+1e-9
v,u=band(p,7e-6)
if not (v<.0016 and u<eps):raise ArithmeticError('p box in L')
if not (A[1]+1e-5<.05<B[1]-6e-5 and .19<min(A[0],B[0])-1e-4 and max(A[0],B[0])+1e-4<.32 and .016<A[1]-1e-5 and B[1]+6e-5<.109):raise ArithmeticError('A,B boxes')
C=np.array([A,B,p])
if not min(np.max(abs(C[i]-C[j])) for i in range(3) for j in range(i))>.0065:raise ArithmeticError('gaps')
if not np.isfinite([v,u]).all():raise ArithmeticError()
print('containments ok',v,u)
# separate period one example, gamma=0.004
s=(2/9)**(1/3)
if not abs((arb(2)/9).root(3)-s)<arb('1e-15'):raise ArithmeticError()
c=np.array([.2532405919804675,.044313422035952295])
H,_=evaluate(c,1e-5);_,b=evaluate(c,0.)
V=arb_mat([[1,0],[-.484,.372]])
J=V.inv()*H*V
err=(np.max(abs(b[:,0]-c)+b[:,1])+1e-12)*mag(V.inv())
if not err.is_finite():raise ArithmeticError()
print('fixed .004',mag(J),err,mag(V),'total',time.time()-t)
if not (mag(V)<1.1 and mag(J)<.9 and err<1e-7):raise ArithmeticError()
