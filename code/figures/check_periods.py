"""Independent enumeration, log/CSV joins and PDF tick check. Run without -O."""
from pathlib import Path
import csv,json,re
import pymupdf
here=Path(__file__).resolve().parent
src=here.parent
out=here/'output'/'current'
branch_data=json.loads((here/'fig1_curves.json').read_text(encoding='utf8'))
flips=list(map(float,json.loads((here/'fig1_start.json').read_text(encoding='utf8'))['flips']))
if not __debug__:
    raise RuntimeError('Run without -O')
fig=json.loads((out/'fig1_data.json').read_text())
assert fig==dict(branch_data,flips=flips[1:])
with pymupdf.open(out/'fig1.pdf') as doc:
    assert len(doc)==1
    page=doc[0]
    assert 'One connected set meets attracting gaits of every period 2j, j ≥ 1' in ' '.join(page.get_text().split())
    segments=[v['items'][0] for v in page.get_drawings() if v.get('width') is not None and abs(v['width']-.9)<.001 and len(v['items'])==1]
expected_lines=[]
a,b=fig['J']
for i,q in enumerate((2,4,8)):
    paths=[v['points'] for v in fig['curves'] if v['q']==q]
    assert len(paths)==q
    for points in paths:
        assert len(points)==46
        assert abs(points[0][0]-flips[i])<1e-7 and abs(points[-1][0]-flips[i+1])<1e-7
for curve in fig['curves']:
    pts=curve['points']
    for (g,x),(u,y) in zip(pts,pts[1:]):
        if u<=a: continue
        if g<a:
            x=((u-a)*x+(a-g)*y)/(u-g)
            g=a
        expected_lines.append([(37+296*(t-a)/(.0183-a),61+67*(.263-v)/.027)
                               for t,v in ((g,x),(u,y))])
assert len(segments)==len(expected_lines)
for segment,pair in zip(segments,expected_lines):
    assert segment[0]=='l'
    for point,(x,y) in zip(segment[1:],pair):
        assert abs(point.x-x)<.001 and abs(point.y-y)<.001
print('fig1: verified title and',len(segments),'branch segments')
log=src/'exploration/slope/reference'
data=json.loads((out/'fig_periods_data.json').read_text())
assert [a,b]==data['J']
with (log/'first_loss.csv').open() as f:
    loss={r['word']:r for r in csv.DictReader(f)}
z={}
for w,g,t,d in re.findall(r'^zero ([01]+) (\S+) (\S+) (\S+)',(log/'log.txt').read_text(encoding='utf8'),re.M):
    assert w not in z
    z[w]=float(g),float(t),float(d)
with pymupdf.open(out/'fig_periods.pdf') as doc:
    ticks=[v['rect'] for v in doc[0].get_drawings() if v.get('width') is not None and abs(v['width']-1.25)<.001 and 35<v['rect'].y0<190]
assert [r['q'] for r in data['rows']]==list(range(2,11))
print('q ell F raw matched ticks missing')
for row in data['rows']:
    q=row['q']
    flips=set()
    for n in range(2**q):
        w=format(n,f'0{q}b')
        rotations={w[k:]+w[:k] for k in range(q)}
        if len(rotations)==q and (q-w.count('1'))%2:
            flips.add(min(rotations))
    assert flips=={w for w in loss if len(w)==q and w.count('0')%2}
    def nu(w):
        pos=[k for k,c in enumerate(w) if c=='1']
        return sum((j-i)%2 for i,j in zip(pos,pos[1:]+[pos[0]+len(w)]))
    f={w for w in flips if nu(w)<q/3}
    assert (len(flips),len(f))==(row['ell'],row['F'])
    matched=f & z.keys()
    for w in matched:
        g,t,d=z[w]
        assert loss[w]['event']=='-1' and g<float(loss[w]['gamma'])
        assert abs(t)<1e-7 and 0<d<1 and abs(t)<1+d
    expected={w:z[w][0] for w in matched if a<=z[w][0]<=b}
    assert expected==row['ticks'] and sorted(f-matched)==sorted(row['missing'])
    assert row['outside_J']=={w:z[w][0] for w in matched-expected.keys()}
    xs=sorted(r.x0 for r in ticks if abs((r.y0+r.y1)/2-(44+17*(q-2)))<8)
    assert len(xs)==len(expected)
    assert all(abs(x-(34+326*(g-a)/(b-a)))<.001 for x,g in zip(xs,sorted(expected.values())))
    print(q,len(flips),len(f),sum(len(w)==q for w in z),len(matched),len(xs),f-matched)
assert len(ticks)==sum(len(r['ticks']) for r in data['rows'])
with (src/'exploration/windows/reference/windows.csv').open() as f:
    windows={r['word']:r for r in csv.DictReader(f) if int(r['q'])<=10}
assert set(windows)=={w for w in loss if 2<=len(w)<=10 and w.count('0')%2 and nu(w)==0}
assert data['window4']=={k:float(windows['0001'][k]) for k in ('a','g0','b')}
assert all(float(r['a'])<z[w][0]<float(r['b']) for w,r in windows.items())
diffs=[(abs(z[w][0]-float(r['g0'])),abs(float(loss[w]['gamma'])-float(r['b']))) for w,r in windows.items()]
print('ticks, windows, max errors g0 and b:',len(ticks),len(windows),*map(max,zip(*diffs)))
assert max(map(max,diffs))<2e-15

