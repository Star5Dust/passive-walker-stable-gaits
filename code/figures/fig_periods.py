from pathlib import Path
import csv, json, math, itertools
import pymupdf
from PIL import ImageFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

here=Path(__file__).resolve().parent
src=here.parent
out=here/'output'/'current'
branch_data=json.loads((here/'fig1_curves.json').read_text(encoding='utf8'))
flips=list(map(float,json.loads((here/'fig1_start.json').read_text(encoding='utf8'))['flips']))
out.mkdir(parents=True,exist_ok=True)
def save(name,data):
    (out/(name+'_data.json')).write_text(json.dumps(data,indent=2),encoding='utf8')
lo,hi=branch_data['J']
def eligible(w):
    gaps=(w+w).split('1')[1:1+w.count('1')]
    return 3*sum(len(g)%2==0 for g in gaps)<len(w)
def covered(w):
    # Condition (6.1) of the paper for the outside pattern omega(w); counts G(q).
    q=len(w)
    omega=[0]*q
    for i in range(q):
        if w[i]=='1':
            d=next(k for k in range(1,q+1) if w[(i+k)%q]=='1')
            omega[i]=d%2  # even number d-1 of symbols 0 before the next symbol 1
    run=any(omega[i]==omega[(i+1)%q]==omega[(i+2)%q]==0 for i in range(q))
    return sum(omega)==0 or 5*sum(omega)<=2*q and run

roots={}
for line in (src/'exploration/slope/reference/log.txt').read_text(encoding='utf8').splitlines():
    if line.startswith('zero '):
        _,w,g,t,p,*_=line.split()
        assert w not in roots
        roots[w]=float(g)
with (src/'exploration/windows/reference/windows.csv').open() as f:
    win=next(r for r in csv.DictReader(f) if r['word']=='0001')
window={k:float(win[k]) for k in ('a','g0','b')}
rows=[]
for q in range(2,11):
    flip=[w for w in map(''.join,itertools.product('01',repeat=q))
          if w.count('0')%2 and all(w<w[i:]+w[:i] for i in range(1,q))]
    words=list(filter(eligible,flip))
    ticks={w:roots[w] for w in words if w in roots and lo<=roots[w]<=hi}
    rows.append(dict(q=q,F=len(words),G=sum(map(covered,flip)),ell=len(flip),ticks=ticks,
                     missing=[w for w in words if w not in roots],
                     outside_J={w:roots[w] for w in words if w in roots and w not in ticks}))
save('fig_periods',dict(J=[lo,hi],rows=rows,window4=window))

for name,file in [('A','arial.ttf'),('B','arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(name,ImageFont.truetype(file,10).path))
W=16*72/2.54
black='#151515'
blue='#0072B2'
red='#D55E00'
gray='#535353'
light='#CACACA'
def begin(name,height):
    global c,H,path
    H=height
    path=out/(name+'.pdf')
    c=Canvas(str(path),pagesize=(W,H),initialFontName='A',invariant=1)
    c.setTitle(name)
def end():
    c.showPage()
    c.save()
    with pymupdf.open(path) as doc:
        page=doc[0]
        assert not page.get_images()
        assert all(doc.extract_font(f[0])[3] for f in page.get_fonts())
        print(path.name,page.rect,page.get_fonts())
        page.get_pixmap(dpi=300).save(path.with_suffix('.png'))
def label(x,y,s,size=10,col=black,align='c',font='A',backing=False):
    width=pdfmetrics.stringWidth(s,font,size)
    x-=width*{'c':.5,'l':0,'r':1}[align]
    assert 0<=x and x+width<W,(s,x,width)
    if backing:
        c.setFillColor(HexColor('#FFFFFF'))
        c.rect(x-2,H-y-size/2,width+4,size,stroke=0,fill=1)
    c.setFillColor(HexColor(col))
    c.setFont(font,size)
    c.drawString(x,H-y-.34*size,s)
def line(x,y,X,Y,col=black,lw=.8,dash=()):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(lw)
    c.setDash(list(dash))
    c.line(x,H-y,X,H-Y)
def dot(x,y,col=black,r=2.3,open_=False):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(.9)
    c.setDash([])
    c.setFillColor(HexColor('#FFFFFF' if open_ else col))
    c.circle(x,H-y,r,fill=1)
def axis(a,b,l,r):
    return lambda x:l+(x-a)*(r-l)/(b-a)
begin('fig_periods',292)
L,R=34,360
X=axis(lo,hi,L,R)
label(L,10,'In W: fixed point p and attracting 2-cycle O',10,black,'l')
label(R,10,'Horseshoe',10,black,'r')
for x in (L,R):
    line(x,18,x,191,gray,.65,(2,2))
label(11,27,'q',10,black,'c','B')
for x,s in [(385,'G(q)'),(411,'F(q)'),(438,'ℓ(q)')]:
    label(x,27,s,10,black,'c','B')
for i,row in enumerate(rows):
    y=44+i*17
    q=row['q']
    for x,value in [(11,q),(385,row['G']),(411,row['F']),(438,row['ell'])]:
        label(x,y,str(value),10)
    if q==3:
        label(L+10,y,'No conclusion for period 3',9.5,gray,'l')
        continue
    line(L,y,R,y,light,.52)
    if q==2:
        dot(L,y)
        label(L+10,y,'O at the left endpoint',9.5,black,'l',backing=True)
    if row['missing']:
        label(R-5,y,f"numerical trace zeros for {len(row['ticks'])} of {row['F']}",9.5,gray,'r',backing=True)
    ts=sorted(map(X,row['ticks'].values()))
    # Nearby ticks occupy separate vertical lanes with unchanged abscissae.
    groups=[]
    for x in ts:
        if not groups or x-groups[-1][-1]>1.45:groups.append([])
        groups[-1].append(x)
    for cluster in groups:
        h=14/len(cluster)
        for j,x in enumerate(cluster):
            line(x,y-7+j*h+.75,x,y-7+(j+1)*h-.75,blue,1.25)
line(L,193,R,193)
for g in [lo,.018,.020,.022,.024,.026,hi]:
    line(X(g),193,X(g),196)
    label(X(g),204,f'{g:.4f}' if g==lo else f'{g:.3f}',9.5)
label(379,203,'γ',11)
line(38,218,38,229,blue,1.25)
label(46,223,'Trace zero (floating point), continued from the F(q) flip saddles',9.5,blue,'l')
label(5,237,'Flip saddles at γ = 0.028:  G(q) as in Theorem 1,  F(q) with fewer than q/3 points outside W,  ℓ(q) all',9.5,black,'l')
line(5,250,448,250,light)
label(6,262,'Period 4',10,black,'l','B')
label(6,277,'Numerical window',9.5,gray,'l')
Z=axis(window['a'],window['b'],139,416)
line(139,264,416,264,gray,1.5)
for k in ('a','g0','b'):
    x=Z(window[k])
    if k=='g0':line(x,258,x,270,blue,1.25)
    else:dot(x,264,gray,2.6,True)
    label(x,280,f"{window[k]:.7f}",9.5,blue if k=='g0' else black)
end()

curves=branch_data['curves']
for i,q in enumerate((2,4,8)):
    lines=[v['points'] for v in curves if v['q']==q]
    assert len(lines)==q
    for ps in lines:
        assert abs(ps[0][0]-flips[i])<1e-7 and abs(ps[-1][0]-flips[i+1])<1e-7
save('fig1',dict(J=[lo,hi],flips=flips[1:],source=branch_data['source'],curves=curves))
begin('fig1',151)
L,R=37,333
title=[('One connected set meets attracting gaits of every period 2',9.5,0),('j',7.5,3.6),(',  j ≥ 1',9.5,0)]
x=(L+R)/2-sum(pdfmetrics.stringWidth(s,'A',size) for s,size,_ in title)/2
for s,size,rise in title: # 2^j with a raised exponent
    label(x,9-rise+.34*(9.5-size),s,size,align='l')
    x+=pdfmetrics.stringWidth(s,'A',size)
line(L,24,L,19)
line(L,19,R,19)
line(R,19,R,24)
T=axis(lo,hi,L,R)
for g in [lo,.020,.024,hi]:
    label(T(g),32,f'{g:.4f}' if g==lo else f'{g:.3f}',9.5)
label(R+22,31,'γ',11)
line(T(lo),40,T(.0183),40,blue,1.6)
line(L,42,L,58,gray,.6,(2,2))
line(T(.0183),42,134,45,gray,.6,(2,2))
line(234,52,R,58,gray,.6,(2,2))
label(184,48,'Numerical branches',9.5,gray)
A=axis(lo,.0183,L,R)
B=axis(.236,.263,128,61)
line(L,61,L,128)
line(L,128,R,128)
for v in (.24,.25,.26):
    line(L-3,B(v),L,B(v))
    label(L-6,B(v),f'{v:.2f}',9,align='r')
label(16,56,'x',10)
for g in (lo,.017,.0175,.018,.0183):
    line(A(g),128,A(g),132)
    label(A(g),141,f'{g:.4f}',9.5)
label(355,141,'γ',11)
colors={2:blue,4:black,8:red}
for v in curves:
    for (g,x),(u,y) in zip(v['points'],v['points'][1:]):
        if u<=lo:continue
        if g<lo:
            x=x+(y-x)*(lo-g)/(u-g)
            g=lo
        c.setLineCap(1)
        line(A(g),B(x),A(u),B(y),colors[v['q']],.9)
c.setLineCap(0)
for q,g in [(2,.0171),(4,.01793),(8,.018215)]:
    label(A(g),92,'q = 2' if q==2 else str(q),10,colors[q],font='B')
# Mechanism from fig1.py in local coordinates.
def ray(p,t,r=1):
    a=math.radians(t)
    return p[0]+r*math.cos(a),p[1]+r*math.sin(a)
def project(p):return 416+61*p[0],108-61*p[1]
def seg(a,b,width=.8):line(*project(a),*project(b),black,width)
def arc(p,r,a,b):
    for k in range(a,b):seg(ray(p,k,r),ray(p,k+1,r),.65)
o=(0,0)
hip=ray(o,103)
left=ray(o,166,1.05)
seg(left,ray(o,-14,.48))
seg(left,ray(left,0,.57),.65)
arc(left,.54,-14,0)
seg(o,ray(o,76,1.02),.65)
seg(o,hip,1.6)
seg(hip,ray(hip,229),1.2)
arc(o,.51,76,103)
arc(hip,.36,229,283)
dot(*project(hip))
for x,y,s in [(0,.65,'θ'),(-.55,.48,'φ'),(-.34,.20,'γ')]:
    label(*project((x,y)),s,10)
end()
