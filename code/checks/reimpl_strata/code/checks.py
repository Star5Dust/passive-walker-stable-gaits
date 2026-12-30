from numeric import *
import arb2,fl,io,contextlib,runpy,re,time,json
def contains(mid,b,v):
    assert b[0]-1e-8<=v<=b[1]+1e-8,"R' outside enclosure"
def pointdet(x,r,z,p):
    return math.cos(2*(1.065+.095*z)*p[0])**2*(x/p[0])**2*(p[2]-2*r/x*p[3])
def hand():
    for n in (2,3):
        a,b,c=paths(np.ones(n,bool),np.arange(n-1),np.arange(1,n))
        assert np.array_equal(np.flatnonzero(b),np.arange(n-1))
        assert np.array_equal(np.flatnonzero(c),np.arange(n-2))
    I=np.array([[0,0],[1,1],[2,2],[3,3],[0,3]])
    O=np.zeros((5,18))
    for t,(i,j) in enumerate(((1,1),(0,0),(3,3),(2,2),(2,2))):
        x,r=center(4,i,j)
        O[t,14:]=x,x,r,r
    x,r=center(4,0,0)
    O[0,14:]=x,x+grid(4)[1][0]/2,r,r+grid(4)[1][1]/2
    s,d=graph(4,I,O)
    assert (0,1) in set(zip(s,d))
    ok,l=cd.scc(5,s,d)
    assert ok.tolist()==[True]*4+[False]
    assert prune(ok,l,np.array([1,0,1,1,0],bool)).tolist()==[True,True,False,False,False]
def reject(n,t,row,actual):
    wx,wr=grid(n)[2]
    x,r,a,b,c,d,e,f=map(float,row[:8])
    m,h,A,B,C,D,E,F,W,R=map(Q,(x,r,a,b,c,d,e,f,wx,wr))
    detq=abs(A*D-B*C)
    rhs=(detq*R+abs(C)*(E+W)+abs(A)*(F+R),detq*W+abs(D)*(E+W)+abs(B)*(F+R))
    fired=set()
    counts=[0,0]
    cand=set()
    for i,j in itertools.product(*ranges(n,row)):
        k=i*n+j
        cand.add(k)
        u,v=center(n,i,j)
        for q,(l,g,w) in enumerate(((-c,a,abs(-c*b+a*d)*wr),(-d,b,abs(-d*a+b*c)*wx))):
            if abs(l*(u-x)+g*(v-r))>w+abs(l)*(e+wx)+abs(g)*(f+wr)+1e-12:
                assert abs(Q(l)*(Q(u)-m)+Q(g)*(Q(v)-h))>rhs[q],(n,t,k,q)
                fired.add(k)
                counts[q]+=1
                break
    assert cand-actual==fired and actual<=cand
    return counts
def first(out,batch,versions,stamp=''):
    p=out/'samples.txt'
    for old in (p,out/'first.ok'):old.unlink(missing_ok=True)
    def log(*args):
        with p.open('a',encoding='utf8') as f:print(*args,file=f)
    log(1,versions,'SHA7 chart9',*[v.hex() for v in left])
    batch('S1','t2',45)
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf):runpy.run_path('t2.py')
    log(2,buf.getvalue())
    viol,fail=map(int,re.search(r'violations (\d+) boxes without an enclosure (\d+)',buf.getvalue()).groups())
    assert viol==0 and fail<=150
    for item in (3,4,5,6):
        rng=np.random.default_rng([20261228,item])
        count={3:50,4:200,5:500,6:60}[item]
        valid=points=0
        failed=[0]*4
        extra=[]
        neg=[]
        times=[]
        slow=.3
        for t in range(count):
            if item==6 or t%20==0:batch('S1',f'{item}.{t}',max(1,slow*1.5) if item==6 else 20*slow+1)
            start=time.process_time()
            n=32<<int(rng.integers(6)) if item<5 else 128<<(t//125) if item==5 else 256<<(t//20)
            i,j,k=int(rng.integers(n)),int(rng.integers(n)),int(rng.integers(1,49))
            z=slab(k) if item==5 or (item<5 and t<count//2) else left
            if item==4:inner=rng.uniform(-1,1,(4,3))
            if item==5:
                data,initial=resolve(n,i,j,z)
                failed[t//125]+=int(data is None)
                points+=initial
                valid+=int(data is not None)
            else:
                data,status,raw,args=fetch(n,i,j,z)
                x,r,_,wx,wr,wz=args[:6]
                if item==3:
                    orig=np.empty(18)
                    ok=cb.cell(*args,orig)
                    if ok and not status:
                        assert orig.tobytes()==raw[:18].tobytes(),(t,orig,raw)
                        valid+=1
                    elif ok:
                        assert status==4
                        extra.append((t,n,i,j,k))
                    else:assert status
                if data and item==4:
                    row,B,D=data
                    E=det(box(x,wx),box(r,wr),box(*z),B)
                    values=[]
                    corners=list(itertools.product((-1,1),repeat=3))
                    for sign in corners+list(inner):
                        a,b,c=np.array([x,r,z[0]])+np.array(sign)*[wx,wr,wz]
                        v=np.empty(8)
                        if fl.Pf(a,b,c,v) or not np.isfinite(v).all():continue
                        points+=1
                        contains(raw[20],B[1],v[1])
                        for h,y in zip(B,v[[0,1,2,3,5,6]]):assert h[0]-1e-8<=y<=h[1]+1e-8,(t,h,y)
                        if E:assert E[0][0]-1e-8<=pointdet(a,b,c,v)<=E[0][1]+1e-8
                        values.append(float(v[1]))
                    if E and len(values)==12:
                        valid+=1
                        if B[1][1]-B[1][0]<.01-2e-8:neg.append((raw[20],B[1],values))
                if item==6:
                    done=data is not None
                    reason=[]
                    for center_only in (False,True):
                        balls=[arb2.ball(a) if center_only and idx<2 else arb2.span(*endpoints((a,w))) for idx,(a,w) in enumerate(zip((x,r,z[0]),(wx,wr,wz)))]
                        res=arb2.run(*balls)
                        if not res or not data:
                            done=False
                            reason.append(('rj',status) if not data else ('Arb',center_only))
                            continue
                        for u,(v,(lo,hi)) in enumerate(zip(res,data[1][:4]+(widen(data[0][12:14]),))):
                            if center_only and not v.rad()<=arb2.A('1e-9'):
                                done=False
                                reason.append((u,str(v.rad())))
                            assert not (v<arb2.A(float(lo)) or v>arb2.A(float(hi))),(t,n,i,j,center_only,u,v,lo,hi)
                            if center_only and (v.mid()<float(lo) or v.mid()>float(hi)):extra.append((t,u))
                            points+=1
                    valid+=done
                    times.append(time.process_time()-start)
                    log('Arb',t,n,i,j,times[-1],done,reason)
            slow=max(slow,time.process_time()-start)
        log(item,'valid',valid,'points/initial',points,'exceptions',extra,'fails5',failed,'negative',len(neg))
        assert valid>={3:40,4:160,5:495,6:54}[item],(item,valid)
        if item==4:(out/'control.json').write_text(json.dumps(neg))
        if item==6:(out/'times.json').write_text(json.dumps(times))
    batch('S1','7')
    hand()
    log(7,'chains corner mixed deleted isolated OK')
    rng=np.random.default_rng([20261228,8])
    sums=np.zeros(2,int)
    valid=0
    for n,size in zip((128,256,512),(17,17,16)):
        batch('S1',f'8.{n}',20)
        O=np.zeros((n*n,18))
        O[:,14:]=5.
        good=[]
        for t in rng.choice(n*n,size,replace=False):
            z=slab(int(rng.integers(1,49)))
            data=fetch(n,*divmod(int(t),n),z)[0]
            O[t],fallback=project(data,grid(n)[2])
            if data and not fallback:good.append(t)
        s,d=graph(n,full(n),O)
        for t in good:
            sums+=reject(n,t,O[t],set(d[s==t]))
        valid+=len(good)
        log(8,n,len(good),'cumulative',sums.tolist())
    assert valid>=40 and sums.sum()>0
    log('PASS',valid,'tightB disjoint 0')
    (out/'first.ok').write_text('8/8 '+stamp)
