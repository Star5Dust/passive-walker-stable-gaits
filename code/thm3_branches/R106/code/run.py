from verify import *
N=650
def point(i):return A(3000015)**2*i/(10**22*N)
def run(i):
    path=root/'logs'/f'b{i:03}.json'
    if path.exists():return plan.read(path)['cpu']
    o=box(point(i),point(i+1))
    o.update(i=i,n=N,a=3000015)
    plan.save(path,o)
    return o['cpu']
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as pool:
        print(sum(pool.map(run,range(N))))
