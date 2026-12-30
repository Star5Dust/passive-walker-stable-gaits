"""Compare rf with the reset formula: print all digits, also at random points off the orbit."""
import numpy as np, json
from taylor_search import step,G,S,N,H
z=np.zeros((8,3));W=np.array(json.load(open('orbits_A.json'))[0])
def rf(p,a):
    th=S*p[0];b=S*a[0]
    return (np.cos(2*b)**2*(p[1]*th*th+1-np.cos(b+G))+np.cos(b-G)-1)/b**2
def rows(P,n,h):
    for p in P:
        a=step(p[0],p[1],G,S,n,h,z); r=rf(p,a)
        print(n,h,p,'reset %.20f formula %.20f diff %.3e'%(a[1],r,r-a[1]))
rows(W,N,H); print('low order: energy no longer conserved, diff must be visible'); rows(W,5,H)
rng=np.random.default_rng(0); print('random'); rows(np.c_[rng.uniform(.19,.32,8),rng.uniform(.016,.109,8)],N,H)
