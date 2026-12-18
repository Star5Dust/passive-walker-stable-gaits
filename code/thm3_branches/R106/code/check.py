from fractions import Fraction as Q
import sys, pathlib
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]/'snapshot/r102_code'))
import plan
P=pathlib.Path(__file__).resolve().parents[1]/'logs'
def need(x,*msg):
    if not x:raise ValueError(msg)
def dy(p):
    m,e=p
    return m*Q(2)**e
def unpack(p):
    c,r=map(dy,p)
    need(r>=0,'radius')
    return c-r,c+r
def faces(rows):
    need(len(rows)==24,'face size')
    out=[]
    for row in rows:
        l,a,b,h=map(dy,row)
        need(l<a<=b<h,'face order')
        out.append((l,a,b,h))
    return out
def margin(face,roots):
    need(len(roots)==len(face)==24,'dimension')
    return min(min(x-l,h-y) for (l,_,_,h),(x,y) in zip(face,roots))
def join(a,b):
    v=margin(a,[(x,y) for _,x,y,_ in b])
    need(v>0,'failed joint')
    return v
def check():
    cpu=0;tails=[]
    for k in range(4):
        for o in range(2):
            d=plan.read(P/f'm{k}-{o}.json')
            need((k,o)==(d['k'],d['o']) and len(d['coefs'])==3 and all(len(r)==[126,84][o] for r in d['coefs']),'model')
            tails.append(d['tail']);cpu+=d['cpu']
    need(min(tails)>0,'strike')
    print('model',cpu,min(tails))
    n=650;a=Q(3000015,10**11)
    need(a>Q(3,10**5),'length')
    rows=[];gaps=[];end=Q(0)
    need(len(list(P.glob('b*.json')))==n,'file count')
    for i in range(n):
        d=plan.read(P/f'b{i:03}.json')
        need((d['i'],d['n'],d['a'])==(i,n,3000015),'grid',i)
        step=Q(d['a'],10**11)**2/d['n']
        need(end==step*d['i'],'coverage');end+=step
        need(0<=d['lip']<1 and 0<=d['K']<1 and min(d['qm'],d['qd'],d['hp'])>0,'bounds',i)
        for key in ('dq','dg'):need(0<d[key][0]<=d[key][1],'derivative',i)
        L=faces(d['left'])
        if i:gaps.append(join(prev,L))
        else:first=L
        prev=faces(d['right']);rows.append(d)
    need(end==a*a and len(gaps)==n-1,'end')
    print('boxes',n,'joints',len(gaps),float(min(gaps)),float(step),float(end))
    for k in ('K','lip','qm','qd','hp','cpu'):print(k,min(d[k] for d in rows),max(d[k] for d in rows))
    for k in ('dq','dg'):print(k,min(d[k][0] for d in rows),max(d[k][1] for d in rows))
    secs=sum(d['cpu'] for d in rows)
    print('box cpu',secs,[rows[i]['cpu'] for i in [0,324,649]])
    e=plan.read(P/'ends.json');w=list(map(unpack,e['endpoint']))
    kernel=list(map(unpack,e['kernel']))
    need(e['omit']==0 and margin(first,kernel)>0,'kernel')
    print('anchor',float(margin(first,kernel)))
    need(margin(prev,w)>0,'last face')
    need(all(l<=u<=v<=h for (_,l,h,_),(u,v) in zip(prev,w)),'refinement')
    reg=e['regular'];x,v,r=[list(map(dy,e[k])) for k in ('x','v','r')]
    need(len(x)==len(v)==25 and len(r)==24,'tube')
    need((reg['lo'],reg['hi'])==(20937307397897668,20937307677132931),'regular')
    need(reg['K']<1 and reg['lip']<1 and len(reg['jury'])==3 and min(reg['jury']+[reg['tail'],reg['hp'],reg['gap']])>0,'regular bounds')
    l,h=Q(reg['lo'],2**60),Q(reg['hi'],2**60)
    p,q=w[-1]
    need(l<p<=q<h and x[-1]==(l+h)/2,'slope')
    d=[(Q(1),Q(1))]+w[12:23]
    margins=[]
    for i in range(24):
        j=i%12
        margins.append(r[i]-max(abs(m+(a if i<12 else -a)*u-x[i]-v[i]*(g-x[-1])) for m in w[j] for u in d[j] for g in (p,q)))
    need(min(margins)>0,'regular inclusion')
    print('slope',float(p),float(q),'slope margin',float(min(p-l,h-q)),'tube',float(min(margins)))
    print('PASS CPU',cpu+secs+e['cpu'])
if __name__=='__main__':check()


