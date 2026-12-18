"""Period dividing two at the lower endpoint, including fixed-point existence."""
from check import *
from contextlib import redirect_stdout

def certify():
    need(s0>0 and (arb('.018')*s0**3).overlaps(arb('.004')))
    print('s',s0)
    centers=np.array([q0,[.24562770499078762,.09702651585030055]])
    for q in centers:
        c=np.r_[q,float(s0.mid())]
        w=np.full(3,.0002)
        P=modelbox(c,w)
        x=list(map(arb,q))
        box=[a+arb(0,'0.000007') for a in x]
        J=val(P,c,w,box+[s0],dirs[:2])-eye
        F=val(P,c,w,x+[s0],[(0,0,0)])-vec(q)
        N=vec(q)-inverse(J)*F
        finite(N.entries())
        print('fixed-point Newton',q,N.entries(),flush=True)
        need(all(abs(a-b)<arb('1e-7') for a,b in zip(N.entries(),x)))
    endpoint(centers)

if __name__=='__main__':
    with open('logs/left_end.txt','w',encoding='utf-8') as log, redirect_stdout(log):
        certify()
        print('wall',time.perf_counter()-start[0])
        print('PASS')
    print('PASS logs/left_end.txt')
