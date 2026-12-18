from tm import *
from pathlib import Path
from flint import arb
lo=np.array([.19,.016,.97]);wid=np.array([.13,.093,.19])
def build():
 t=time.time();out=[];bad={}
 def visit(i,n,depth):
  c=lo+wid*(i+.5)/n;w=.68*wid/n
  try:
   b,X,L,a,u,res,k=run(c,w)
   if not (np.isfinite([b,X,L]).all() and np.isfinite(a+u+res) and low(b)>.01 and max(norm(X),norm(L))<1):raise ArithmeticError(c)
   if X[-1]<3e-5 and L[-1]<.0002:
    out.append(([*i,*n],c,w,[X,L],[a,u,res,k,low(b)]));return
   reason='wide'
  except ValueError as e:reason=str(e)
  bad[reason]=bad.get(reason,0)+1
  if depth>=6:raise ArithmeticError(c,w,bad)
  j=[0,2,1][depth%3];n=n.copy();n[j]*=2
  for l in range(2):
   h=i.copy();h[j]=2*h[j]+l;visit(h,n,depth+1)
 for i in np.ndindex(8,32,4):visit(np.array(i),np.array([8,32,4]),0)
 keys,c,w,p,stats=map(np.array,zip(*out))
 print(len(out),bad,keys[:,3:].max(0),stats.min(0),stats.max(0),p[:,:,-1].max(0),time.time()-t)
 np.savez('logs/map.npz',keys=keys,c=c,w=w,p=p,stats=stats)
if __name__=='__main__':build()
