from check import *
from math import comb
if not __debug__:raise RuntimeError
def divisors(q):
    return [d for d in range(1,q+1,2) if q%d==0]
@lru_cache(None)
def mu(d):
    return 1 if d==1 else -sum(mu(t) for t in divisors(d) if t<d)
def step(state,letter):
    parity,odd,n=state
    return (1-parity,1-odd,n) if letter=='0' else (0,odd,n+1-parity)
def transition(state,word):
    for letter in word:state=step(state,letter)
    return state
def blocks(q):
    k=q//3+1;m=q-2*k
    assert 0<=m and 3*m<q and k>=2
    for word in ('1','00','01'):
        for odd in range(2):
            assert transition((0,odd,0),word)==(0,odd^(word=='01'),int(word=='1'))
    for j in range(1,k+1,2):
        assert (2*(k-j)+j)%2==1 and m+2*k==q
    return comb(m+k,k)*2**(k-1)
raw=Counter()
for init in (0,1):
    states=Counter({(init,0,0):1})
    for q in range(1,21):
        nxt=Counter()
        for state,num in states.items():
            for letter in '01':nxt[step(state,letter)]+=num
        states=nxt
        assert sum(states.values())==2**q
        for (end,odd,n),num in states.items():
            if end==init and odd:raw[q,n]+=num
print('q F N0 blockWords')
for q in range(2,21):
    assert sum(raw[q,n] for n in range(q+1))==2**(q-1)-q%2
    counts=[]
    for n in range((q-1)//3+1):
        val=sum(mu(d)*raw[q//d,n//d] for d in divisors(q) if n%d==0)
        assert val>=0 and val%q==0
        counts.append(val//q)
    h=q//2
    assert counts[0]*h==(0 if q%2 else sum(mu(d)*2**(h//d-1) for d in divisors(h)))
    print(q,sum(counts),counts[0],blocks(q) if q>=4 else '-')
print('seconds',time.monotonic()-start,sha)
