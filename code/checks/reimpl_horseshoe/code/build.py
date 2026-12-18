import time
start=time.perf_counter()
from tm import *
from flint import arb
s=(28/18)**(1/3)
for sign in [-1,1]:
 if not abs(((arb(28)/1000+sign*arb('1e-16'))*1000/18).root(3)-arb(s))<arb('3e-15'):raise ArithmeticError()
out=[]
def cell(x,r,h,k,n=0):
 a,v,j,m=run(x,r,2*h,2*k,s)
 if not np.all(np.isfinite(a)) or not np.isfinite(v+m):raise ArithmeticError()
 if v<=0:
  if n>=5:raise ValueError((x,r,v,j,m))
  for i in [-1,1]:
   for l in [-1,1]:cell(x+i*h/2,r+l*k/2,h/2,k/2,n+1)
 else:out.append([x,r,h,k,v,j,m,*a])
for i in range(44):
 for j in range(78):
  cell(.19+(i+.5)*.003,.016+(j+.5)*.0012,.001500000001,.000600000001)
d=np.array(out)
print(len(out),d[:,4:7].min(0),d[:,4:7].max(0),np.percentile(d[:,-1],[0,50,90,100]))
np.save('logs/map.npy',d)
print('seconds',time.perf_counter()-start)
