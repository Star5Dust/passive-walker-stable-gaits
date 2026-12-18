from flow import *
import json
def pack(a):
    s=a.str(36)
    assert A(s).contains(a)
    return s
def generate(n):
    X,g,k=data(n);t=time.time()

    with open('logs/jets%d.jsonl'%n,'w') as f:
        for i,x in enumerate(X[:-1]):

            e=A(0,'2e-9' if n==1 or i<n else '1e-10')
            D,m=jet(x,g,False)
            H,m=jet([v+e for v in x],g+A(0,'1e-11'),True)
            row=m[:5]+sum(([u.v]+u.d+v.s for u,v in zip(D,H)),[])
            print(json.dumps(list(map(pack,row))),file=f,flush=True)
            if i%10==0:print(i,time.time()-t,flush=True)
    print('elapsed',time.time()-t)
if __name__=='__main__':generate(int(sys.argv[1]))

