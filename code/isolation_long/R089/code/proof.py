from ball import *
from local import *
g=.004
N=2**27
Z,_=scc(g,end=N,verbose=True,exact=lambda X:direct(X,g)[0])
for r in [.044,.1]:
 p,J=fixed(g,r);Y=Z[abs(Z[:,1]-r)<.01]
 print('center',*p,len(Y),abs(Y-p).max(0)+(hi-lo)/(2*N))
 e=2e-8
 assert (abs(Y-p)+(hi-lo)/(2*N)<1.99e-8).all()
 P,D=ball(*p,g,e,0,True)
 F,_=ball(*p,g,0,0,True)
 F=np.array(F)-np.array([A(str(x)) for x in p])
 def obj(M):return np.array([[A(str(x)) for x in row] for row in M])
 I=obj(np.eye(2));C=obj(np.linalg.inv(J-np.eye(2)))
 def det(M):return M[0,0]*M[1,1]-M[0,1]*M[1,0]
 assert abs(det(C))>0
 K=-C@F+(I-C@(D-I))@np.array([A(0,1.99e-8)]*2)
 print('K',K,'D',D,det(D),D.trace()**2-4*det(D))
 assert all(abs(q)<A('1e-9') for q in K)
 V=np.linalg.eig(J)[1]
 if r<.05:V=np.stack([V[:,0].real,V[:,0].imag],1)
 V=obj(V);U=np.array([[V[1,1],-V[0,1]],[-V[1,0],V[0,0]]])/det(V)
 B=U@D@V
 print('B',B)
 if r<.05:
  assert (abs(B).sum(1)<A('.9')).all() and D.trace()**2<4*det(D) and det(D)<1
 else:
  assert abs(B[0,0])+abs(B[0,1])<A('.7') and B[1,1]-abs(B[1,0])>3 and det(D)>1 and D.trace()**2>4*det(D)
assert len(Z)==sum((abs(Z[:,1]-r)<.01).sum() for r in [.044,.1])
print('seconds',time.perf_counter()-start)

