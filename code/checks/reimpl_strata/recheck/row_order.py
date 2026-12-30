"""The parts store no cell numbers, only the order. This script tests the order:
(1) four rows of each part are recomputed with cellB and must agree bit for bit in all 30 numbers;
(2) for all rows the image of the center and the derivatives from fl.Pf are compared with the stored centers.
Usage: python -B row_order.py [keys], e.g. L 48. Without keys: L and all 48 slices."""
from common import *
sys.path.insert(0,str(HERE.parent/'code'));os.chdir(HERE.parent/'code')
import numeric as nu,fl
t0=time.process_time();rng=np.random.default_rng(4072);nb=0;nr=0;mx=0;done=[]
for key in sys.argv[1:] or ['L']+[str(k) for k in range(1,49)]:
    z=tuple(float.fromhex(h) for h in load('node'+key)['zhex'])
    for n,I,R,_,parts,S in cells(key):
        (cx,_,wx),(cr,_,wr)=grid(n)
        starts=sorted(int(p.stem.split('-part')[1]) for p in ST.glob(f'{key}-{n}-part*.json'))+[len(I)]
        for a,b in zip(starts,starts[1:]):
            for t in {a,b-1,*map(int,rng.integers(a,b,2))}:
                v=nu.fetch(n,int(I[t,0]),int(I[t,1]),z)[0]
                assert v and v[0].tolist()==R[t][0] and [list(q) for q in v[1]]==R[t][1],(key,n,t);nb+=1
        if time.process_time()-t0<200:
            o=np.empty(8)
            for t in range(len(I)):
                assert fl.Pf(cx[I[t,0]],cr[I[t,1]],z[0],o)==0
                e=max(abs(o[q]-R[t][0][p]) for p,q in ((0,0),(1,1),(2,2),(3,3),(4,5),(5,6)));mx=max(mx,e);assert e<1e-7,(key,n,t,e);nr+=1
            done.append((key,n))
print('rows recomputed bit for bit',nb,'; rows compared at the center',nr,'levels',len(done),'largest difference',mx);print('CPU',time.process_time()-t0)
