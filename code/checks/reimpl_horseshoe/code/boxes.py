from graph import *
G=np.load('logs/graph.npz')
i,j,x,r,u,v,n=G.values()
E=x*x*r*1000
def ranges(p,f):
 # propagate all histories and futures as bitsets
 def paths(k,u,v):
  a=(r>.06).astype(int)
  b=1<<a
  for t in range(k):
   z=np.zeros_like(b)
   np.bitwise_or.at(z,v,b[u])
   b=z<<(a*2**(t+1))
  return b
 pre=paths(p,u,v)
 post=paths(f,v,u)
 lo=[];hi=[]
 for w in range(2**(p+f+1)):
  rev=int(format(w>>f,'0%db'%(p+1))[::-1],2)
  m=((pre&(1<<rev))>0)&((post&(1<<(w%(2**(f+1)))))>0)
  lo.append(min(E[m]));hi.append(max(E[m]))
 return np.array([lo,hi])
def inv(U,V):
 z=U*0+.25
 for k in range(7):z-=(H(z,U)-V)/((H(z+1e-6,U)-H(z-1e-6,U))*5e5)
 return z
def approx(U,V):
 z=inv(U,V);q=V/(1000*z*z)
 ix=np.clip(((z-.19)/.003).astype(int),0,43);ir=np.clip(((q-.016)/.0012).astype(int),0,77)
 t=data[ix*78+ir]
 a=(z-t[...,0])/.003;b=(q-t[...,1])/.0012
 y=sum(t[...,7+k]*a**l*b**m for k,(l,m) in enumerate(ij))
 return H(y,V)
def boxes(p,f):
 vals=ranges(p,f)
 w=np.arange(vals.shape[1]);bit=w>>f&1
 for k in range(30):
  old=vals.copy()
  for d in range(2):
   l=d^bit^1
   U=(2*l-1)*np.maximum(*[(2*l-1)*vals[l,w//2+t*len(w)//2] for t in range(2)])
   W=(2*l-1)*np.maximum(*[(2*l-1)*vals[l,(w*2+t)%len(w)] for t in range(2)])
   V=vals[d]
   vals[d]=V+(W-approx(U,V))/((approx(U,V+.00001)-approx(U,V-.00001))*5e4)+(2*d-1)*.0006
  if np.max(abs(old-vals))<1e-9:break
 U0=np.minimum(vals[0,w//2],vals[0,w//2+len(w)//2])
 U1=np.maximum(vals[1,w//2],vals[1,w//2+len(w)//2])
 X0=inv(U0,vals[1]);X1=inv(U1,vals[0])
 R0=vals[0]/1000/X1**2;R1=vals[1]/1000/X0**2
 print(p,f,k,np.max(abs(old-vals)),R0.min(),R1.max(),X0.min(),X1.max(),np.max(vals[1]-vals[0]))
 return vals,U0,U1

