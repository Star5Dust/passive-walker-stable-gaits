"""Every dropped edge of every level: L>R in exact integer arithmetic on the binary64 values."""
from common import *
t0=time.process_time()
def fx(x):
    a,b=float(x).as_integer_ratio();return a<<(P-b.bit_length()+1)
P=140
count=[0,0]
for key in [str(k) for k in range(1,49)]+['L']:
    for n,I,R,_,_,S in cells(key):
        G=grid(n);(cx,_,wx),(cr,_,wr)=G
        O=np.array([r[0] for r in R]);s,d,rej,prog,gap,err=edges(n,I,O,G)
        for x in np.concatenate([O[:,:8].ravel(),cx,cr,[wx,wr]]):assert float(x).as_integer_ratio()[1].bit_length()-1<=P
        W0,W1=fx(wx),fx(wr);CX=[fx(x) for x in cx];CR=[fx(x) for x in cr];one=1<<P
        w=gap.argmax(0);last=-1
        for t in np.flatnonzero(rej).tolist():
            a=int(s[t])
            if a!=last:
                last=a;c0,c1,A,B,C,D,e0,e1=[fx(x) for x in O[a,:8]];det=abs(A*D-B*C)
                R1=det*W1+(abs(C)*(e0+W0)+abs(A)*(e1+W1))*one
                R2=det*W0+(abs(D)*(e0+W0)+abs(B)*(e1+W1))*one
            i,j=I[d[t]];y1=CX[i]-c0;y2=CR[j]-c1
            if w[t]==0:assert abs(A*y2-C*y1)*one>R1
            else:assert abs(B*y2-D*y1)*one>R2
            count[w[t]]+=1
print('dropped edges checked exactly (first, second normal)',count,'total',sum(count));print('PASS CPU',time.process_time()-t0)
