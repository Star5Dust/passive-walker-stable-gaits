"""Summary written by the parent process. PASS is decided here from the stored records, not from the flags alone."""
import json,math
from fractions import Fraction as Q
NAMES=('0','10','11')
LIMITS=tuple(map(Q,('.410','1.030','1.880')))
JLO,JHI=Q('.0165'),Q('.028')
def dump(v):return json.dumps(v,ensure_ascii=False)
def write(path,s):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(s,encoding='utf8')
    tmp.replace(path)
def gamma(z):return Q('.018')*(Q('1.065')+Q('.095')*z)**3
def nominal(key):
    k=int(key.rstrip('LR'))
    a,b=Q(k-25,24),Q(k-24,24)
    for side in key[len(str(k)):]:
        mid=(a+b)/2
        if side=='L':b=mid
        else:a=mid
    return a,b
def box(v):
    z,w=(Q(float.fromhex(h)) for h in v['zhex'])
    return z-w,z+w
class Store:
    def __init__(self,folder):self.folder=folder
    def get(self,k):
        f=self.folder/(k+'.json')
        return json.loads(f.read_text(encoding='utf8')) if f.exists() else {}
    def many(self,pattern):return [self.get(p.stem) for p in self.folder.glob(pattern+'.json')]
    def rows(self,key,n):
        """Number of stored cells and of cells without an enclosure; the parts must follow each other without gaps."""
        parts=sorted((int(p.stem.split('-part')[1]),p) for p in self.folder.glob(f'{key}-{n}-part*.json'))
        total=none=0
        for start,p in parts:
            if start!=total:return -1,none
            rows=json.loads(p.read_text(encoding='utf8'))['rows']
            total+=len(rows)
            none+=sum(r is None for r in rows)
        return total,none
def chain(st,key,node,bad):
    """Every level contains all children of the cells kept before it, and every cell has a stored enclosure."""
    say=lambda s:bad.append(f'{key}: {s}')
    expect=None
    last={}
    for v in node['levels']:
        n=v['n']
        rec=st.get(f'{key}-{n}')
        if not rec or 'stop' in rec['stats']:say(f'level {n} missing');return {}
        s=rec['stats']
        if any(s.get(k)!=v.get(k) for k in ('N','failed','cyclic','unknown','H','gap','edges')):say(f'level {n} differs from the node record')
        if expect is None:
            if key=='L':ok=n==64 or (n==128 and node['levels'][0].get('discarded'))
            else:ok=n==32
            if ok:expect=n*n
            elif key[-1] in 'LR' and key!='L' and n==512:expect=len(st.get(key[:-1]+'-512').get('I',()))
            else:say(f'first level {n}');return {}
        elif n!=2*last['n']:say(f'level {n} after {last["n"]}')
        total,none=st.rows(key,n)
        if not total==expect==s['N']:say(f'level {n} has {total} stored cells, {s["N"]} recorded, {expect} expected')
        if none or s['failed']:say(f'level {n} has cells without an enclosure')
        kept=len(rec['I'])
        if kept!=(s['remaining'] if key=='L' else s['cyclic']):say(f'level {n} keeps {kept} cells')
        expect=None if v.get('discarded') else 4*kept
        last=dict(s,n=n)
    if last.get('n')!=node.get('n'):say('last level differs from the node record')
    return last
def check_left(st):
    bad=[]
    L=st.get('nodeL')
    if L.get('status')!='done':return ['L: not finished']
    a,b=box(L)
    if not gamma(a)<JLO<gamma(b):bad.append('L: the parameter box does not contain the left end')
    last=chain(st,'L',L,bad)
    for v in L['levels']:
        if not v.get('discarded') and not (isinstance(v['gap'],int) and v['gap']>=1):bad.append(f'L: cyclic cell at the boundary, n={v["n"]}')
    H=last.get('H')
    if not H or len(H)!=3 or H[2]!=0:bad.append(f'L: H3 not empty at the last level, H={H}')
    return bad
def check_slices(st,nodes):
    bad=[]
    leaves=sorted((v for v in nodes if v['status']!='split'),key=lambda v:nominal(v['key']))
    end=Q(-1)
    covered=[]
    for v in leaves:
        key=v['key']
        a,b=nominal(key)
        if a!=end:bad.append(f'{key}: slices do not meet at {a}')
        end=b
        if v['status']=='outside J':
            if not (gamma(a)>JHI or gamma(b)<JLO):bad.append(f'{key}: wrongly excluded')
            continue
        if v['status']!='done':bad.append(f'{key}: status {v["status"]}');continue
        l,h=box(v)
        if not l<=a<b<=h:bad.append(f'{key}: the stored box does not contain the slice')
        g=[max(JLO,gamma(a)),min(JHI,gamma(b))]
        if [Q(x) for x in v['gamma']]!=g:bad.append(f'{key}: slope interval')
        covered.append(g)
        last=chain(st,key,v,bad)
        if last.get('unknown')!=0 or last.get('unresolved')!=0 or last.get('infinite')!=0:bad.append(f'{key}: unresolved cells')
        top=last.get('top',[])
        if top!=v['top'] or len(top)!=3 or sum(last.get('counts',[]))<last.get('cyclic',1):bad.append(f'{key}: class records');continue
        for h,(cells,count,limit) in enumerate(zip(top,last['counts'],LIMITS)):
            if len(cells)!=min(100,count):bad.append(f'{key}: class {NAMES[h]} records')
            if any(not math.isfinite(c['U']) or Q(c['U'])>limit for c in cells):bad.append(f'{key}: class {NAMES[h]} over limit')
            if any(p['U']<q['U'] for p,q in zip(cells,cells[1:])):bad.append(f'{key}: class {NAMES[h]} order')
    if end!=1 or not leaves:bad.append(f'slices end at {end}, not at 1')
    for p,q in zip(covered,covered[1:]):
        if p[1]!=q[0]:bad.append(f'slopes not covered between {p[1]} and {q[0]}')
    if not covered or covered[0][0]!=JLO or covered[-1][1]!=JHI:bad.append('the slices do not cover [0.0165,0.028]')
    return bad
def report(out,total,error,mode,stamp):
    st=Store(out/'state')
    get=st.get
    L=get('nodeL')
    levels=L.get('levels') or sorted([dict(v['stats'],cpu=v['cpu']) for v in st.many('L-[0-9]*') if 'stats' in v],key=lambda x:x['n'])
    if levels:write(out/'left.json',dump(L or dict(levels=levels)))
    nodes=sorted(st.many('node[0-9]*'),key=lambda v:Q(v['nominal'][0]))
    leaves=[v for v in nodes if v['status']!='split']
    passed=[v for v in leaves if v['status']=='done']
    if nodes:
        write(out/'determinant.jsonl',''.join(dump(v)+'\n' for v in leaves))
        write(out/'split.json',dump([v for v in nodes if v['status']=='split']))
    maxima=[]
    for h,limit in enumerate(LIMITS):
        items=[v['top'][h][0] for v in passed if v['top'][h]]
        if not items:maxima.append('empty');continue
        best=min(items,key=lambda x:(-x['U'],nominal(x['key'])[0],*x['ij']))
        maxima.append([best['U'],best['key'],best['ij'],math.nextafter(float(limit-Q(best['U'])),-math.inf)])
    neg=get('negative')
    if neg:write(out/'negative_controls.txt',dump(neg))
    try:stage1=(out.parent/'out/first.ok').read_text()=='8/8 '+stamp
    except OSError:stage1=False
    common=[s for s,ok in (('stage 1 missing or made by other programs',stage1),('negative controls missing or failed',neg.get('ok') is True)) if not ok]
    if get('candidate'):common.append('candidate orbit '+dump(get('candidate')))
    left,slices=check_left(st),check_slices(st,nodes)
    L_open=common+left+([] if get('replayL').get('ok') is True else ['L: clean replay missing'])
    A_open=common+slices+([] if get('replayA').get('ok') is True else ['clean replay of one slice missing'])+([] if get('Aok').get('ok') is True else ['slices: run not finished'])
    def verdict(v):return 'PASS' if mode in ('main','arb') and not v else 'NOT PASSED'
    s4a,s4b,s5=get('S4a'),get('S4b'),get('S5')
    summary=[
        f"Proposition L {verdict(L_open)}  open items {dump(L_open)}",
        f"  levels {dump([{k:v.get(k) for k in ('n','N','failed','cyclic','gap','components','edges','deleted_components','deleted','margin','remaining','H')} for v in levels])}",
        f"Proposition A {verdict(A_open)}  open items {dump(A_open[:20])}{' and more' if len(A_open)>20 else ''}",
        f"  slices finished {len(passed)}  outside J {sum(v['status']=='outside J' for v in leaves)}  largest U, slice, cell, margin per class {dump(maxima)}",
        f"Data checks alone: L {'ok' if not left else 'open'}, A {'ok' if not slices else 'open'}",
        'Negative controls '+dump(neg)+'  replay of L '+dump(get('replayL'))+'  replay of a slice '+dump(get('replayA')),
        'Stopped '+dump([get('ordinary'),get('end'),error]),
        f'CPU before this summary {total:.1f} s, see cpu.txt.',
        'The results are conditional on the paddings of rj.py, on binary64 rounding to nearest, and on NumPy, Numba and SciPy.',
        'The premise that p and O are the only periodic orbits inside W at the left end is not checked here.']
    if s4a or s4b or s5:
        summary.append(f"Ball arithmetic (gives no confirmation unless ok is true): cells with the largest U {dump(dict(ok=s4a.get('ok'),tested=s4a.get('tested'),undecided=len(s4a.get('unresolved',()))))}  remaining cells of L {dump(s4b)}  edge pieces of (S1) {dump(s5)}")
    if mode!='main':summary.insert(0,{'part':'Partial run: Proposition L and slice 48 only. NOT PASSED is expected.','arb':'Ball-arithmetic runs only.'}.get(mode,'Small sample, tests the control flow only.'))
    write(out/'summary.txt','\n'.join(summary)+'\n')
    return not L_open and not A_open
