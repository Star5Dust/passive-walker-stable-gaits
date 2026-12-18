from d4 import *
s=(.0165/.018)**(1/3)
def start():
 if not abs((arb(11)/12).root(3)-s)<arb('1e-15'):raise ArithmeticError()
 Q,C,W,P=load();I=np.indices((64,64)).reshape(2,-1).T
 for j in range(6,20):
  n=2**j
  if j==6:lookup=Q[:,:,0]
  if j in [10,14,17]:
   k={10:128,14:512,17:1024}[j]
   lookup=np.full((k,k),-1,dtype=np.int64);out=[]
   for a,b in np.unique(I*k//n,axis=0):
    c=np.r_[lo[:2]+(np.array([a,b])+.5)*wid[:2]/k,s];w=np.r_[.68*wid[:2]/k,.0001]
    _,X,R,*_=run(c,w)
    if not (np.isfinite([X,R]).all() and max(norm(X),norm(R))<1):raise ArithmeticError()
    lookup[a,b]=len(out);out.append((c,w,[X,R]))
   C,W,P=map(np.array,zip(*out))
  if (lookup[I[:,0]*len(lookup)//n,I[:,1]*len(lookup)//n]<0).any():raise ArithmeticError()
  L,U,B=batch(I,n,s,1e-15,lookup,C,W,P)
  if not np.isfinite(B).all():raise ArithmeticError()
  mask,*_=cut(I,B,n,s,1e-15)
  I=I[mask];I=I[cyc(n,I,L[mask],U[mask])]
  print(n,len(I),len(P),flush=True)
  if j==19:break
  I=(I[:,None,:]*2+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2)
  I=I[np.lexsort((I[:,1],I[:,0]))]
 Z=lo[:2]+(I+.5)*wid[:2]/n
 for h in [Z[:,1]<.038,(Z[:,1]>=.038)&(Z[:,1]<.046),Z[:,1]>=.046]:
  print(Z[h].min(0),Z[h].max(0))
 w=wid[:2]/(2*n)
 if not (np.isfinite(Z).all() and np.isfinite(w).all()):raise ArithmeticError()
 return Z,w
if __name__=='__main__':
 t=time.time();Z,w=start();np.savez('logs/start.npz',Z=Z,w=w);print(time.time()-t)
