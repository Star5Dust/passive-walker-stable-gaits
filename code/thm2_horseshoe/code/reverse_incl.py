import json, math
from mpmath import iv
iv.dps=30
H=json.load(open('code/hsets_g028.json')); SM=json.load(open('logs/v2_sets_summary.json')); assert SM['ALL_VERIFIED']
G=iv.mpf(['0.027995','0.028005']); s=(G/iv.mpf('0.018'))**(iv.mpf(1)/3); e=1e-12
n=m=tot=bad=0; W=[9,-9,9,-9]
for line in open('logs/v2_sets.jsonl'):
    d=json.loads(line); assert d['ok']; tot+=1
    _,i,x1,x2,y1,y2=d['task']
    assert all(map(math.isfinite,(x1,x2,y1,y2)))
    if not any(q['cls']=='in' for q in d['out'].values()): continue
    n+=1; h=H[i]
    a0,a1=[iv.mpf(v) for v in h['al']]; b0,b1=[iv.mpf(v) for v in h['be']]
    for lo,hi in SM['ysep'][i]:
        assert math.isfinite(lo) and math.isfinite(hi)
        u,v=max(y1,lo-e),min(y2,hi+e)
        if u>v: continue
        m+=1; K=4
        for p in range(K):
          for q in range(K):
            X=iv.mpf([x1+(x2-x1)*p/K-e,x1+(x2-x1)*(p+1)/K+e]); Y=iv.mpf([u+(v-u)*q/K-e,u+(v-u)*(q+1)/K+e])
            al=(a0+a1)/2+X*(a1-a0)/2; be=(b0+b1)/2+Y*(b1-b0)/2
            th=iv.mpf(h['zr'][0])+iv.mpf(h['A'][0][0])*al+iv.mpf(h['A'][0][1])*be
            S=iv.mpf(h['zr'][1])+iv.mpf(h['A'][1][0])*al+iv.mpf(h['A'][1][1])*be
            om=S-th; x=th/s; r=(om**2/2-2*iv.sin((th-G)/2)**2)/th**2
            w=[float(x.a),float(x.b),float(r.a),float(r.b)]
            assert all(map(math.isfinite,w+[float(om.a),float(om.b)]))
            if not(w[0]>.19 and w[1]<.32 and w[2]>.016 and w[3]<.109 and om.b<0): bad+=1; print('bad',i,x1,x2,y1,y2,w)
            W=[min(W[0],w[0]),max(W[1],w[1]),min(W[2],w[2]),max(W[3],w[3])]
print(tot,'boxes;',n,'with a successor;',m,'box parts with successor and possible predecessor; outside int R:',bad,'; hull x,r',W)
