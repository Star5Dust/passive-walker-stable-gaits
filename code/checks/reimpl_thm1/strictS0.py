"""Run next to maps.py. Certify the location and value of the minimum clearance."""
import time
start=time.perf_counter()
cpu=time.process_time()
import argparse
from fractions import Fraction as Q
import maps as M
import numpy as np

def require(test,msg):
    if not test:
        raise ArithmeticError(msg)

def gamma(z):
    return Q(".018")*(Q("1.065")+Q(".095")*z)**3

def box(i,a,b):
    m=float((a+b)/2)
    w=max(Q(m)-a,b-Q(m))
    radius=float(w)
    if Q(radius)<w:
        radius=float(np.nextafter(radius,np.inf))
    require(Q(m)-Q(radius)<=a<=b<=Q(m)+Q(radius),"input")
    return M.var(i,m,radius,4)

def bounds(j,i=0):
    m,w=map(Q,j[:,i])
    require(w>=0,"radius")
    return m-w,m+w

def pieces(a,b,n):
    for i in range(n):
        yield a+(b-a)*i/n,a+(b-a)*(i+1)/n

def main(negative):
    lo,hi=Q(-1),Q(1)
    require(gamma(lo)<Q(".0165")<Q(".028")<gamma(hi),"J")
    a,b,e=Q("-.0045"),Q(".023"),Q(".00032")
    floor=Q(".031" if negative else ".016")
    # Isolate z at the upper slope using exact arithmetic.
    l,h=Q(".8"),hi
    require(gamma(l)<Q(".028"),"root")
    for _ in range(60):
        m=(l+h)/2
        if gamma(m)<Q(".028"):
            l=m
        else:
            h=m
    def chart(t,u,z):
        den=M.jc(M.jm(M.poly(M.K_,z,M.T1),t,M.T1),1.)
        require(bounds(den)[0]>0,"denominator")
        x,r=M.fromstrip(t,u,z,1,M.T1)
        require(np.isfinite([x,r]).all(),"chart")
        return x,r
    end=box(0,b,b)
    bottom=box(1,-e,-e)
    rmin=bounds(chart(end,bottom,box(2,l,h))[1])
    u=box(1,-e,e)
    ts=[box(0,p,q) for p,q in pieces(a,b,32)]
    n=0
    for left,right,count in [(lo,Q(".8"),180),(Q(".8"),hi,20)]:
        for p,q in pieces(left,right,count):
            z=box(2,p,q)
            for t in ts:
                x,r=chart(t,u,z)
                xl,xh=bounds(x)
                require(Q(".245")<xl and xh<Q(".275") and bounds(r)[1]<Q(".046"),"other faces")
                require(bounds(r,1)[1]<0,"dr/dt")
                n+=1
            r=chart(end,bottom,z)[1]
            if q<=Q(".8"):
                require(bounds(r)[0]>rmin[1],"earlier z")
            else:
                require(bounds(r,3)[1]<0,"dr/dz")
    low,high=rmin[0]-floor,rmin[1]-floor
    scale=10**14
    print("boxes",n,"bottom face",str(floor),"clearance bracket units 1e-14",
          (low*scale).__floor__(),(high*scale).__ceil__())
    require(0<low<=high<Q(".045"),"clearance")
    print("PASS minimum at gamma=.028, t=.023, u=-.00032")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--negative",action="store_true",help="raise the lower r face to .031")
    try:
        main(parser.parse_args().negative)
    finally:
        print("wall",time.perf_counter()-start,"CPU",time.process_time()-cpu,flush=True)
