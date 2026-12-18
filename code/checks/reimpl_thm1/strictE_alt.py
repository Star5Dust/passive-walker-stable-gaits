"""Run next to strictE.py. Use the same cover and full-box image intervals."""
import time
start = time.perf_counter()
cpu = time.process_time()
import argparse
from fractions import Fraction as Q
import strictCD as S
import numpy as np
from math import nextafter, inf

def require(test, msg):
    if not test:
        raise ArithmeticError(msg)

def gamma(z):
    return Q(".018")*(Q("1.065")+Q(".095")*z)**3

def down(x):
    return str((x*10**12).__floor__()) + "e-12"

def main(negative):
    z, wz = S.zof(.0165), 1e-12
    require(gamma(Q(z)-Q(wz)) < Q(".0165") < gamma(Q(z)+Q(wz)), "slope")
    I = np.array([(i,j) for i in range(64) for j in range(64)])
    for L in range(6,15):
        C,o,s,d,wx,wr = S.level(I,L,z,wz,2)
        require(np.isfinite(o).all() and (o[:,14]<=o[:,15]).all(), "cell enclosure")
        kw = (C[:,1]-wr < .05+1e-12) | (o[:,12] < S.ee+1e-12)
        ok,l = S.scc(len(I),s,d,kw)
        labs = np.unique(l[ok])
        print(L,len(I),ok.sum(),len(labs),flush=True)
        if L<14:
            I = S.sub(I[ok])
    require(len(labs)==2, "component count")
    ids = [np.flatnonzero(ok & (l==q)) for q in labs]
    require(sorted(map(len,ids))==[49,100], "cover differs from E.txt")
    B = max(ids,key=len)
    mean = C[B,0].mean()  # only labels cells
    right = C[B,0]>mean
    groups = [B[~right], B[right]]
    require(all(map(len,groups)), "empty cluster")
    def hull(G):
        return min(Q(C[i,0])-Q(wx) for i in G), max(Q(C[i,0])+Q(wx) for i in G)
    def image(G):
        return (min(Q(nextafter(o[i,14],-inf)) for i in G),
                max(Q(nextafter(o[i,15],inf)) for i in G))
    a,b = map(hull,groups)
    require(a[1]<Q(".25")<b[0], "cluster split")
    gaps = []
    for k,G in enumerate(groups):
        p = image(G)
        target = (a,b)[1-k if negative else k]
        gap = p[0]-target[1] if k==0 else target[0]-p[1]
        gaps.append(gap)
        print("cluster",k,len(G),"x and Px (display only)",
              tuple(map(float,(a,b)[k])),tuple(map(float,p)),
              "target",1-k if negative else k,"gap floor",down(gap))
    require(min(gaps)>0, "x separation failed")
    print("PASS minimum separation >=",down(min(gaps)))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--negative", action="store_true", help="test against opposite targets")
    try:
        main(parser.parse_args().negative)
    finally:
        print("wall",time.perf_counter()-start,"CPU",time.process_time()-cpu,flush=True)
