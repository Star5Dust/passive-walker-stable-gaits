"""Independent exact endpoint checker. No import of the integration kernel."""
from fractions import Fraction as F
import argparse,math
from plan import arguments,groups,folder,read,boxfile,children,UNIT,end

def need(ok,msg):
    if not ok: raise ValueError(msg)
def dy(pair):
    m,e=pair
    need(type(m)==type(e)==int,'bad dyadic')
    return F(m)*F(2)**e
def decode(face):
    need(len(face)==24,'missing coordinate')
    values=[tuple(map(dy,row)) for row in face]
    for a,b,c,d in values:need(a<b<=c<d,'invalid face')
    return values
def margin(source,target):
    return min(min(b-x,y-c) for (_,b,c,_),(x,_,_,y) in zip(source,target))
def join(a,b):
    need(a['hi']==b['lo'],'coverage gap/overlap')
    x,y=a['right'],b['left']
    r=max(margin(x,y),margin(y,x))
    need(r>0,f"no common root certificate at {a['hi']}")
    return float(r)
def amp(face):
    return ((face[0][1]-face[12][2])/2,(face[0][2]-face[12][1])/2)
def inspect(path,rows,label):
    boxes=[];files=set();cpu=0.
    def visit(l,h,term):
        nonlocal cpu
        file=boxfile(path,l,h)
        d=read(file)
        files.add(file)
        need((d['lo'],d['hi'],d['terminal'])==(l,h,term),file)
        cpu+=d['cpu']
        if d['ok'] is False:
            sub=children(l,h,term)
            need(sub,f"failed leaf {file}")
            for row in sub:visit(*row)
            return
        need(d['ok'] is True and l<h,file)
        p,m,r=d['jury']
        need(all(math.isfinite(x) and x>0 for x in (p,r,d['tail'],d['gap'],d['hp'])),file)
        need(0<=d['lip']<1 and 0<=d['K']<1,file)
        if term:
            a,b=d['dq']
            need(l<end<h and math.isfinite(a) and a<=b<0 and d['anchor']>0,file)
        else:need(math.isfinite(m) and m>0,file)
        for key in ('left','right'):d[key]=decode(d[key])
        boxes.append(d)
    for row in rows:visit(*row)
    need(files==set(path.glob('*.json')),'unexpected files')
    need(boxes[0]['lo']==rows[0][0] and sum(d['terminal'] for d in boxes)==int(rows[-1][2]) and boxes[-1]['terminal']==rows[-1][2],'endpoints')
    seams=[join(a,b) for a,b in zip(boxes,boxes[1:])]
    regular=[d for d in boxes if not d['terminal']]
    need(len(regular)>=10,'short run')
    widths=[(d['hi']-d['lo'])/UNIT for d in regular]
    print(path.name,'regular',len(regular),'splits',len(files)-len(boxes),'joins',len(seams),'min slack',min(seams))
    print('ticks',boxes[0]['lo'],boxes[-1]['hi'],'width',min(widths),max(widths),'cpu',cpu,'fresh',sum(d['fresh'] for d in boxes))
    print('max K,lip',*[max(d[k] for d in regular) for k in ('K','lip')],'min jury',*[min(d['jury'][i] for d in regular) for i in range(3)],'min gap,tail,hp',*[min(d[k] for d in regular) for k in ('gap','tail','hp')])
    if path.name in ('birth','full'):
        low=amp(boxes[0]['left'])
        need(low[1]<F(label),'lower amplitude')
        upper=next((d for d in regular if amp(d['right'])[0]>F(label)),None)
        need(upper is not None,'upper amplitude')
        print('amplitude bracket',float(low[1]),float(amp(upper['right'])[0]),'at right tick',upper['hi'])
    if boxes[-1]['terminal']:
        print('terminal',{k:v for k,v in boxes[-1].items() if k not in ('left','right')})
if __name__=='__main__':
    args=arguments(argparse.ArgumentParser())
    for name,rows in groups(args.a0,args.pilot).items():
        inspect(folder(args.a0,args.pilot)/name,rows,args.a0)
    print('PASS: three separate samples' if args.pilot else 'PASS: connected regular and terminal cover')

