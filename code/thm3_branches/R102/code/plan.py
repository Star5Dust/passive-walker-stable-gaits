from pathlib import Path
import math, json, hashlib, os
ROOT=Path(__file__).resolve().parents[1]
UNIT=1<<60
g3=.018160119563569219
end=round(.018264811850481626*UNIT)
edge=round(1e-7*UNIT)
MIN=round(1e-13*UNIT)
choices=('1e-4','3e-5','1e-5')
def mesh(label):
    a=float(label)
    x0=111.098022*a*a+425000*a**4
    left=round((g3+x0-width(x0)*.45)*UNIT)
    stop=end-edge
    rows=[]
    while left<stop:
        step=round(width(left/UNIT-g3)*UNIT)
        step=min(step,round(.65*(end-left)))
        if stop-left<1.4*step:step=stop-left
        rows.append((left,left+step,False))
        left+=step
    return rows+[(stop,end+edge,True)]
def width(x):
    return min(.011*x,1.8e-11*(x/1.111e-8)**1.5,4e-7)
def groups(label,pilot):
    rows=mesh(label)
    if not pilot:return {'full':rows}
    i=min(range(len(rows)),key=lambda i:abs(rows[i][0]/UNIT-.01821446733531))
    return {'birth':rows[:10],'middle':rows[i:i+10],'last':rows[-11:]}
def folder(label,pilot):
    return ROOT/'logs'/(('pilot-' if pilot else 'run-')+label)
def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()
def write(path,d):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(d,allow_nan=False),encoding='utf8')
    os.replace(tmp,path)
def boxfile(path,l,h):return path/f'{l}-{h}.json'
def read(path):
    d=json.loads(path.read_text(encoding='utf8'))
    if d.pop('hash')!=digest(d):raise ValueError(f'checksum {path}')
    return d
def save(path,d):
    write(path,dict(d,hash=digest(d)))
def children(l,h,terminal):
    if terminal:
        if h-l<4*MIN:return []
        r=(h-l)//4
        return [(l,end-r,False),(end-r,end+r,True)]
    if h-l<2*MIN:return []
    m=(l+h)//2
    return [(l,m,False),(m,h,False)]
def arguments(parser):
    parser.add_argument('--a0',choices=choices,default='1e-4')
    parser.add_argument('--pilot',action='store_true')
    return parser.parse_args()

