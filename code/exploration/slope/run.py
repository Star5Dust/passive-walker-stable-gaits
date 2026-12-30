from pathlib import Path
src=(Path(__file__).resolve().parents[1]/'windows/scan.py').read_text(encoding='utf-8-sig')
pre=src.split('def tracepath')[0]
for a,b in [('(12,32,13)','(16,36,13)'),('.25+.03*u','.255+.066*u'),('x-.25)/.03','x-.255)/.066'),('dx/.03','dx/.066'),('.045','.042'),('.65','1.0'),('max(norm(u),norm(v),abs(z))>1','max(norm(u),norm(v),abs(z))>1.01')]:pre=pre.replace(a,b)
exec(pre)
exec('def constraint'+src.split('def constraint')[1].split('def refine')[0])
G=[.028,.027,.025,.023,.022,.021,.020,.0195,.019,.0185]
windows={i['word']:float(i['b']) for i in csv.DictReader(open('../../windows/reference/windows.csv'))}
def solve(Y,g):
 U=pack(Y,g)
 for _ in range(14):
  f,M,t,p=ev(U)
  if norm(f)<1e-13:return U,t,p
  U[:-1]-=np.linalg.solve(M[:,:-1],f)
 raise ValueError('solve')
def follow(w):
 U,t,p=solve(seed(w),.028)
 assert ''.join(str(int(r>.05)) for r in unpack(U)[0][:,1])==w and abs(t)>1+p
 S={.028:U};d=np.zeros_like(U);d[-1]=-1
 f,M,*_=ev(U);d=unit(np.linalg.solve(np.vstack((M,d)),np.r_[0*f,1]))
 h=.002;end=.0169 if w in windows else .01849
 while U[-1]>5*end:
  if elapsed()>900:raise TimeoutError
  try:V,e,l,b=arc(U,d,h)
  except ValueError:
   h/=2
   if h<1e-10:raise
   continue
  k=np.sign(t)
  if k*l<=1+b or e[-1]>=0:
   try:A=guess(U+(V-U)*((t-k*(1+p))/(t-l-k*(p-b))),k)
   except ValueError:
    if h<1e-9:raise
    h/=2
    continue
   if norm(A-U)>2*h:
    h/=2
    continue
   V=A
  for g in G[1:]:
   if V[-1]<=5*g<U[-1]:
    B=U+(V-U)*((U[-1]-5*g)/(U[-1]-V[-1]))
    S[g]=solve(unpack(B)[0],g)[0]
  assert inside(*unpack(V))[0]>0
  if k*l<=1+b or e[-1]>=0:return S,int(k),A
  U,d,t,p=V,e,l,b;h=min(.002 if U[-1]>.1 else .00045,h*1.4)
 return S,0,U
def continuation():
 out={};loss={};sign={}
 for n in range(1,11):
  for a in itertools.product('01',repeat=n):
   w=''.join(a)
   if any(w>=w[i:]+w[:i] for i in range(1,n)):continue
   try:S,k,A=follow(w)
   except Exception:
    print('error',w);raise
   out[w]=S;sign[w]=k
   if k:loss[w]=A
  print(n,sum(len(w)==n for w in out),sum(len(w) for w in out if n%len(w)==0),len(loss),elapsed())
 for i in range(2):
  for w,(F,J) in batch(loss,.08).items():loss[w]=correct(loss[w],sign[w],(F,J))
 check=batch(loss,.08)
 exec(Path("../sinks.py").read_text(encoding="utf-8-sig"))
 with open('first_loss.csv','w',newline='') as file:
  writer=csv.writer(file);writer.writerow(['word','period','W028','event','gamma','b','diff','res','traceError','Rclearance'])
  for w in sorted(out,key=lambda w:-loss[w][-1] if w in loss else 0):
   row=[w,len(w),int(inside(*unpack(out[w][.028]))[1])]
   if w in loss:
    Y,g=unpack(loss[w]);F,J=check[w];t,p=prod(J)
    row.extend([sign[w],g,windows.get(w,''),g-windows[w] if w in windows else '',norm(err(Y,F)),t-sign[w]*(1+p),inside(Y,g)[0]])
   else:row.extend(['censored',.0185])
   writer.writerow(row)
 for g in G:
  Y=np.vstack([unpack(s[g])[0] for s in out.values() if g in s])
  np.save(str(g),Y)
  if g==.028:
   F,J=exact(inp(Y,g))
   print('all direct closure',norm(F-np.vstack([np.roll(unpack(s[g])[0],-1,axis=0) for s in out.values()])))
   print('csv diff',max(norm(unpack(out[w][g])[0]-y) for w,(y,t) in data.items()))
   print('W count',sum(inside(*unpack(s[g]))[1] for s in out.values()))
  print(g,len(Y),Y.min(0),Y.max(0))
if __name__=='__main__':
 continuation()
 if Path('../grid.py').exists():exec(Path('../grid.py').read_text(encoding='utf-8-sig'))

 exec(Path('../summary.py').read_text(encoding='utf-8-sig'))
