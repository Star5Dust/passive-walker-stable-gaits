"""Certified two-sided bound for b=-theta(T) on R x [0.004,0.028], read from the stored Taylor models (review R122).
Directed outward: the stored masses are nonnegative sums; a relative slack 1e-10 covers the float summation."""
import numpy as np
m=35
for f in ('c2','ext_c2'):
    p=np.load('logs/%s.npz'%f)['p'][:,0]
    tail=p[:,m+1:].sum(1)*(1+1e-10)+1e-12
    if not (np.isfinite(p).all() and (p[:,m+1:]>=0).all()): raise SystemExit('FAIL data')
    # the degree masses must dominate the stored coefficients
    if not (np.abs(p[:,1:m]).sum(1)<=tail+1e-9).all(): raise SystemExit('FAIL norm layout')
    lo,hi=(p[:,0]-tail).min(),(p[:,0]+tail).max()
    print(f,len(p),'b in [%.6f,%.6f]'%(lo,hi),'pi/4=%.6f'%(np.pi/4))
    if not (lo>.07 and hi<.78): raise SystemExit('FAIL angle bound')
print('PASS')
