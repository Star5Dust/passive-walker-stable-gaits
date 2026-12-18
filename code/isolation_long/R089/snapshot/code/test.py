import numpy as np,wk
def saddle(g,n):
 x,M,*_=wk.newton([.25,-.243] if n==1 else [.24,-.236],g,n)
 l,V=np.linalg.eig(M);i=np.argsort(-abs(l));V=V[:,i];V*=np.sign(V[0])
 return x,l[i],V
if __name__=='__main__':
 for g,n in [(.0178,1),(.0178,2),(.01861,1),(.01842,2),(.024,1)]:
  x,l,V=saddle(g,n);print(g,n,x,l,V,wk.stride(x,g,True)[1])
  if g in (.01861,.01842):
   for s in [-.0001,.0001]:
    y=x+s*V[:,0]
    for k in range(17):
     print(k,*np.round(y,8),*np.round(np.linalg.solve(V,y-x)*1e3,5))
     y=wk.itn(y,g,n)[1]
 for g in [.0178,.024]:
  print(wk.newton([.242,-.249] if g<.02 else [.265,-.28],g,1))
