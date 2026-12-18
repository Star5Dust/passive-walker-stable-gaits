from style import *
def branches(G):
 for i,n in enumerate([2,4,8]):
  lo,hi=G[i:i+2]
  if n==2:
   y=state(.261,.033,hi)
   for _ in range(120):y=step(*y,hi,.005)
  else:y=np.load(P/f'thm3_branches/paper2/p{n}_crit.npy').reshape(-1,3)[0,:2]
  def cycle(y,g):
   z=[y]
   for _ in range(n):z.append(step(*z[-1],g,.004))
   return np.array(z)
  U=np.linspace(1,.025,45);Z=[]
  for u in U:
   g=lo+(hi-lo)*u*u
   if Z:
    z=Z[-1];y=z[0]+(u/prev-1)*(z[0]-z[n//2])/2
   r=solve(lambda x:cycle(x,g)[-1]-x,y,tol=1e-11)
   z=cycle(r.x,g)
   assert np.max(abs(z[-1]-z[0]))<1e-9 and abs(z[0,0]-z[n//2,0])>1e-6,(n,u,r.x)
   Z.append(z[:-1]);prev=u
  a=np.array(Z)
  z=(a[-1]+np.roll(a[-1],n//2,axis=0))/2
  yield np.r_[lo,lo+(hi-lo)*U[::-1]**2],np.concatenate([z[None],a[::-1]])