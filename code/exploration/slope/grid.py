lo=np.array([.19,.016]);width=np.array([.13,.093])
def grid(g,n,I,dg=0):
 h=width/n;Y=lo+h*(I+.5)
 F,J=fast(Y,g)
 J=J[:,:,:2]
 D0=np.linalg.det(J);DE=D0*0;E=np.zeros_like(J);extra=np.zeros_like(F)
 for a,b in itertools.product([-.5,.5],repeat=2):
  for delta in ([-dg,dg] if dg else [0]):
   Z,K=fast(Y+h*[a,b],g+delta)
   DE=np.maximum(DE,abs(np.linalg.det(K[:,:,:2])-D0))
   E=np.maximum(E,abs(K[:,:,:2]-J))
   extra=np.maximum(extra,abs(Z-F-J@(h*[a,b])))
 E=E*1.05+1e-7
 extra=extra*1.15+1e-9
 rad=abs(J)@(h/2)+extra
 L=np.floor((F-rad-lo)/h).astype(int).clip(0,n)
 H=np.ceil((F+rad-lo)/h).astype(int).clip(0,n)
 count=(H-L).prod(1)
 s=np.repeat(np.arange(len(I)),count)
 k=np.arange(len(s))-(count.cumsum()-count)[s];w=(H-L)[s,1]
 ids=I[:,0]*n+I[:,1]
 z=(L[s,0]+k//w)*n+L[s,1]+k%w
 t=np.searchsorted(ids,z).clip(0,len(I)-1)
 ok=ids[t]==z;s,t=s[ok],t[ok]
 for j in range(2):
  u=J[:,::-1,j]*[1,-1]
  keep=abs((u[s]*(Y[t]-F[s])).sum(1))<=((abs(u)*(h/2+extra)).sum(1)+abs((u*J[:,:,1-j]).sum(1))*h[1-j]/2)[s]
  s,t=s[keep],t[keep]
 while True:
  use=(np.bincount(s,minlength=len(I))>0)&(np.bincount(t,minlength=len(I))>0)
  ok=use[s]&use[t]
  if ok.all():break
  s,t=s[ok],t[ok]
 a=use.cumsum()-1
 global detlo,dethi
 detlo=(D0-1.1*DE-1e-7)[use];dethi=(D0+1.1*DE+1e-7)[use]
 return I[use],J[use],E[use],a[s],a[t]
def wrap(x):return (x+np.pi/2)%np.pi-np.pi/2
def cone(J,E,s,t,inv,alt=False):
 if inv:
  J=J[:,::-1,::-1].transpose(0,2,1)*[[1,-1],[-1,1]]
  E=E[:,::-1,::-1].transpose(0,2,1)
  s,t=t,s
 m=len(J)
 a=np.zeros(m);r=a.copy()
 if inv and not alt:
  Q=J@J.transpose(0,2,1)
  a=.5*np.arctan2(2*Q[:,0,1],Q[:,0,0]-Q[:,1,1])
 for i in range(55):
  # bound direction errors at both endpoints by disks
  ang=np.stack([a-r,a+r],1)
  v=np.stack([cos(ang),sin(ang)],1)
  y=J@v;e=E@abs(v)
  d=np.hypot(*y.transpose(1,0,2));err=np.hypot(*e.transpose(1,0,2))
  y=np.arctan2(y[:,1],y[:,0])
  c=wrap(y[:,1]-y[:,0])
  if i>=5 and (np.any(c< -1e-10) or (d<=err).any()):return
  q=np.arcsin(np.minimum(err/d,1))
  mid=y[:,0]+c/2
  low=np.full(m,np.inf);high=-low
  rel=wrap(mid[s]-a[t])
  np.minimum.at(low,t,rel-c[s]/2-q[s,0])
  np.maximum.at(high,t,rel+c[s]/2+q[s,1])
  if i>=5 and np.all((low>-r)&(high<r)):
   # if image wedge acute and min singular direction excluded
   val=(d-err).min(1)
   # exact center matrix minimum on angle interval, subtract Frobenius radius
   A,B,C=(J.transpose(0,2,1)@J)[:,[0,0,1],[0,1,1]].T
   amin=.5*np.arctan2(2*B,A-C)+np.pi/2
   val=np.where(abs(wrap(a-amin))<=r,np.sqrt(np.maximum(0,(A+C-np.hypot(A-C,2*B))/2)),d.min(1))-np.linalg.norm(E,axis=(1,2))
   if inv:
    U=abs(J)+E
    val/=dethi
   if val.min()<=0:return
   return a,r,val
  a+=(low+high)/2
  r=(high-low)/2+1e-6
  if r.max()>1.5:return
def assess(g,n,I,J,E,s,t,dg):
 ids=I[:,0]*n+I[:,1]
 P=np.load(str(g)+'.npy') if g in G else np.empty((0,2))
 miss=len(P)-np.isin(np.floor((P-lo)*n/width).astype(int)@[n,1],ids).sum()
 assert not miss
 j=np.unique(I[:,1]);k=np.argmax(np.diff(j))
 gap=(j[k+1]-j[k]-1)*width[1]/n
 cut=lo[1]+(j[k+1]+j[k]+1)*width[1]/(2*n)
 det=detlo.min()
 cross=np.flatnonzero((lo[1]+j*width[1]/n<=.05)&(lo[1]+(j+1)*width[1]/n>=.05))
 gap50=0 if len(cross) else (j[lo[1]+j*width[1]/n>.05].min()-j[lo[1]+j*width[1]/n<.05].max()-1)*width[1]/n
 labels=(lo[1]+(I[:,1]+.5)*width[1]/n>.05).astype(int)
 trans=np.bincount(2*labels[s]+labels[t],minlength=4)
 mids=lo[1]+(j[:-1]+j[1:]+1)*width[1]/(2*n)
 l=np.argmax(np.where((mids>.047)&(mids<.063),np.diff(j),0))
 row=dict(midgap=(j[l+1]-j[l]-1)*width[1]/n,midcut=mids[l],g=g,dg=dg,n=n,cells=len(I),edges=len(s),boundary=int(((I==0)|(I==n-1)).any()),points=len(P),miss=miss,gap=gap,cut=cut,det=det,gap50=gap50,trans=str(trans))
 u=cone(J,E,s,t,False);v=cone(J,E,s,t,True)
 if v is None:v=cone(J,E,s,t,True,True)
 row.update(N=0,expand='',contract='',angle='',weakN=0,weakRate="")
 if u is not None:
  l=np.log(u[2]);x=l.copy()
  if v is not None:
   row['angle']=np.degrees((abs(wrap(u[0]-v[0]))-u[1]-v[1]).min())
   b=np.log(v[2]);y=b.copy()
  for N in range(1,81):
   if x.min()>0 and not row['weakN']:row['weakN']=N;row['weakRate']=np.exp(x.min()/N)
   if v is not None and x.min()>0 and y.min()>0 and row['angle']>0 and det>0:
    row.update(N=N,expand=np.exp(x.min()/N),contract=np.exp(-y.min()/N));break
   xx=np.full(len(I),np.inf);np.minimum.at(xx,t,x[s]);x=xx+l
   if v is not None:
    yy=np.full(len(I),np.inf);np.minimum.at(yy,t,y[s]);y=yy+b
 print('grid',*row.values(),elapsed())
 return row
def sweep(g,dg=0,limit=4096,weak=False):
 n=64;I=np.indices((n,n)).reshape(2,-1).T;calls=0
 while True:
  I=I[np.argsort(I@[n,1])]
  calls+=len(I)
  I,J,E,s,t=grid(g,n,I,dg)
  if n>=512:
   row=assess(g,n,I,J,E,s,t,dg)
   row['calls']=calls
   if row['N'] or (weak and row['weakN']) or n>=limit:return row
  I=(2*I[:,None,:]+np.array([[0,0],[0,1],[1,0],[1,1]])).reshape(-1,2);n*=2

rows=[]
def record(row):
 rows.append(row)
 with open('margins.csv','w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
for g in G:record(sweep(g))
for g,d in [(.027,.00005),(.025,.000025),(.024,.000025),(.023,.00001),(.0225,.000005)]:
 record(sweep(g,d,2048))
def strip(a,b,depth=0):
 row=sweep((a+b)/2,(b-a)/2,1024 if depth==0 else 2048,True)
 if row['weakN'] or depth>=3:
  record(row);return [row]
 c=(a+b)/2
 return strip(a,c,depth+1)+strip(c,b,depth+1)
cum=0;total=0
for a,b,num in [(.024,.028,40),(.023,.024,10),(.0225,.023,5)]:
 z=np.linspace(a,b,num+1)
 rr=[r for i,j in zip(z,z[1:]) for r in strip(i,j)]
 cc=sum(r['calls'] for r in rr);cum+=cc
 seconds=497.6687083244324*4/27594
 print('strip',a,b,len(rr),'width',min(2*r['dg'] for r in rr),max(2*r['dg'] for r in rr),'n',max(r['n'] for r in rr),'cells',sum(r['cells'] for r in rr),'calls',cc,cum,'unit',seconds,'hours',cum*seconds/3600,'weakfails',sum(not r['weakN'] for r in rr),'weakmin',min(r['weakRate'] or 0 for r in rr),'strongfails',sum(not r['N'] for r in rr))
for a in [.022,.020,.0195]:
 r=next(r for r in rows if r['g']==a and not r['dg'])
 count=round((.0225-a)/.00001)
 print('failed budget scenario',a,count,r['cells'],r['calls'],cum+count*r['calls'],(cum+count*r['calls'])*seconds/3600)
