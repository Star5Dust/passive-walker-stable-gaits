print('word g det at unit')
roots={}
for w in loss:
 t,p=prod(check[w][1])
 print(w,loss[w][-1]/5,p)
 if p<1 and sign[w]<0:
  try:
   A=guess(loss[w],0)
   if norm(A-loss[w])<.01:roots[w]=A
  except (ValueError,np.linalg.LinAlgError):pass
for i in range(3):
 for w,(F,J) in batch(roots,.08).items():roots[w]=correct(roots[w],0,(F,J))
for w,(F,J) in batch(roots,.10).items():
 Y,g=unpack(roots[w]);t,p=prod(J)
 print('zero',w,g,t,p,np.sqrt(p),norm(err(Y,F)),inside(Y,g))
 if w in ('000111','0001111','00011','00011111','000111111','0001111111'):print(Y)

for w in ['000111','00011111','0001111111']:
 Y,g=unpack(roots[w]);A=pack(Y,g)
 for it in range(3):
  Y,g=unpack(A)
  F,J=exact(inp(Y,g),-2e-13)
  t,p=prod(J)
  print('adaptive',w,it,g,t,p,np.sqrt(p),norm(err(Y,F)),inside(Y,g),min(np.linalg.norm(Y[1:]-Y[0],axis=1)))
  if it==2:print(Y)
  A=correct(A,0,(F,J))
