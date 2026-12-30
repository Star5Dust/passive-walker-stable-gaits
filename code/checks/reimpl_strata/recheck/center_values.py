"""Sample, not a proof: |det| at the centers of the 300 cells with the largest U (100 per class), exact rational points, 96-bit balls."""
from common import *
sys.path.insert(0,str(HERE.parent/'code'))
import arb2 as ar
t0=time.process_time();A=ar.A;bad=[];und=[];res=[[],[],[]];rad=0
slices=[load(f'node{k}') for k in range(1,49)]
top=[sorted((c for v in slices for c in v['top'][h]),key=lambda c:(-c['U'],int(c['key']),*c['ij']))[:100] for h in range(3)]
for h in range(3):
    for i in range(100):
        c=top[h][i];n=c['n'];a,b=c['ij'];k=int(c['key'])
        x=X0+DX*Q(2*a+1,2*n);r=R0+DR*Q(2*b+1,2*n);z=Q(2*k-49,48)
        v=ar.run(ar.ball(x),ar.ball(r),ar.ball(z))
        if v is None:und.append((h,i));continue
        X,Rp,a1,b1,_=v;s=A('1.065')+A('.095')*ar.ball(z)
        d=abs((2*s*X).cos()**2*(ar.ball(x)/X)**2*(a1-2*ar.ball(r)/ar.ball(x)*b1))
        rad=max(rad,float(d.rad()));U=A(c['U'])
        # class of the point itself
        cls=0 if r<RS else 1 if Rp<ar.ball(RS) else 2
        if not d<=U:bad.append((h,i,float(d.mid()),c['U']))
        res[h].append((c['U']-float(d.mid()),float(d.mid()),c['U'],k,(a,b),cls))
for h in range(3):
    q=res[h];print('class',('0','10','11')[h],'cells',len(q),'values',min(x[1] for x in q),max(x[1] for x in q),'U minus value, least/largest',min(q)[0],max(q)[0],'least at',min(q)[1:6],'points of another class',sum(x[5]!=h for x in q))
print('above U',bad,'undecided',und,'largest radius',rad);print('CPU',time.process_time()-t0)
