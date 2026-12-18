from run import *
from fold import batch
def direct(X,g):
 Y,J,D=batch(aw(X,g),g,.12)
 def basis(X):
  a,w=aw(X,g).T;r=X[:,1]
  L=np.zeros((len(a),2,2));L[:,0,0]=scale(g)[0];L[:,1,0]=(2*r*a+np.sin(a-g))/w*scale(g)[0];L[:,1,1]=a*a/w
  return L
 Z=ar(Y,g)
 return Z,np.linalg.solve(basis(Z),J[:,:,:2]@basis(X))
def fixed(g,r):
 p=root(lambda x:direct(x[None],g)[0][0]-x,[.25,r],tol=1e-11).x
 J=direct(p[None],g)[1][0]
 return p,J
if __name__=='__main__':
 for g in np.arange(4,25)*.001:
  for r in [.044,.1]:
   p,J=fixed(g,r);print(g,p,np.linalg.eigvals(J),np.linalg.det(J),abs(J.trace())-2*np.sqrt(abs(np.linalg.det(J))))
   if g==.004:
    Z,P=scc(g,end=16384,verbose=False);Z=Z[abs(Z[:,1]-r)<.01];print(len(Z),Z.min(0),Z.max(0),J)
    V=np.linalg.eig(J)[1];print(V)
    if np.iscomplexobj(V):V=np.stack([V[:,0].real,V[:,0].imag],1)
    h=np.max(abs((Z-p)@np.linalg.inv(V).T),0)+np.abs(np.linalg.inv(V))@((hi-lo)/32768)
    d=h.max()*1.1
    B=p+np.mgrid[-1:1:15j,-1:1:15j].reshape(2,-1).T@V.T*d
    A=np.linalg.inv(V)@direct(B,g)[1]@V
    print('d',d,A.min(0),A.max(0),np.linalg.norm(A,axis=(1,2),ord=2).max())
 print('seconds',time.perf_counter()-start)
