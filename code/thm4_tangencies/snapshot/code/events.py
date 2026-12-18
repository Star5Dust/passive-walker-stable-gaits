from flow import *
for n in (1,2):
    X,g,k=data(n);t=time.time()
    ms=[]
    for i,x in enumerate(X[:-1]):
        e=A(0,'2e-9' if n==1 or i<n else '1e-10')
        ms.append(jet([v+e for v in x],g+A(0,'1e-11'),'events'))
    print(n,time.time()-t,[min(b.lower() for b in a) for a in zip(*ms)])
