import time,orbit,pw2
from flint import ctx,arb,arb_mat
t=time.perf_counter()
ctx.prec=160
pw2.N=19
z=[arb(l.split()[i][1:])+arb(0,'1e-26') for l in open('crit8_hp_output.txt') if l.startswith('stride') for i in (3,7,11)]
g=arb('0.01826481185048162581741305785228502086766')+arb(0,'1e-39')
assert len(z)==24
A=orbit.evaluate_orbit(z,g)
J=arb_mat([f.d[:-1] for f in A['F']])
v=J.solve(arb_mat([[-f.d[-1]] for f in A['F']]))
q=A['q']['q_minus']
dq=q.d[-1]+sum(u*v[i,0] for i,u in enumerate(q.d[:-1]))
print('det',A['det'].v,'dq',dq,'seconds',time.perf_counter()-t,time.process_time())
assert dq<0 and A['det'].v<1
