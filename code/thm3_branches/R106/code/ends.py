from run import *
def interval(row):return A(tuple(row[1])).union(A(tuple(row[2])))
def ends():
    starttime=time.process_time()
    z,l=anchor()
    w=[interval(x) for x in plan.read(root/'logs/b649.json')['right']]
    a=A(3000015)/10**11;b=a*a
    for _ in range(3):
        m=[x.mid() for x in w]
        F,J,_,_=system(m,b)
        C=mid(mid(J).inv())
        R=I-C*system(w,b)[1]
        w=vec(col(m)-C*F+R*(col(w)-col(m)))
    print('end',w[-1])
    import proof
    L,H,_=plan.mesh('3e-5')[0]
    H=(L+H)//2
    data,x,Q,_=proof.prepare(L,H,None,3)
    reg=proof.trial(data,x,Q,L,H,False)
    v=data[-1]
    t=ball(A(H-L)/(2*plan.UNIT))
    r=[ball((abs(y)+[1,1,20][i%3])*t.rad()/32) for i,y in enumerate(v[:-1])]
    z8=[u+sign*a*d for sign in [1,-1] for u,d in zip(w,dvec(w))]
    print('range',A(L)/plan.UNIT,A(H)/plan.UNIT)
    margins=[s.rad()-abs(p-u-y*(w[-1]-x[-1])) for s,p,u,y in zip(r,z8,x,v)]
    print('margin',min(map(lo,margins)))
    need(all(y>0 for y in margins) and w[-1]>A(L)/plan.UNIT and w[-1]<A(H)/plan.UNIT,'end')
    plan.save(root/'logs/ends.json',dict(kernel=list(map(enc,z)),omit=l,endpoint=list(map(enc,w)),
        regular=reg,x=list(map(pack,x)),v=list(map(pack,v)),r=[pack(s.rad()) for s in r],cpu=time.process_time()-starttime))
if __name__=='__main__':ends()
