"""Compare results in out/ with the archived run in reference/, bit for bit apart from CPU times.
Usage: python -B compare_reference.py part   (stage 1, Proposition L, slice 48)
       python -B compare_reference.py main   (stage 1, Proposition L, all slices)
The stored enclosures are compared through one SHA-256 value per level (reference/rows.sha256)."""
import sys,json,hashlib,re
from pathlib import Path
root=Path(__file__).resolve().parent.parent
def strip(v):
    if isinstance(v,(list,tuple)):return [strip(x) for x in v]
    if isinstance(v,dict):return {k:strip(x) for k,x in v.items() if k!='cpu'}
    return v.hex() if isinstance(v,float) else v
def digest(state,key,n):
    """Hash of all enclosures of one level in cell order, independent of the division into parts."""
    parts=sorted((int(p.stem.split('-part')[1]),p) for p in state.glob(f'{key}-{n}-part*.json'))
    rows=[]
    for start,p in parts:
        assert start==len(rows),p.name
        rows+=json.loads(p.read_text(encoding='utf8'))['rows']
    return hashlib.sha256(json.dumps(strip(rows)).encode()).hexdigest(),len(rows)
def samples(path):
    """Stage 1 without the measured times."""
    s=re.sub(r'mean time \S+','mean time',path.read_text(encoding='utf8'))
    s=re.sub(r'(?m)^(\d+ \S+ [23] fail .* lin \S+) \S+$',r'\1',s)
    return re.sub(r'(?m)^(Arb \d+ \d+ \d+ \d+) \S+',r'\1',s)
def main(kind):
    out,ref=root/'out',root/'reference'
    state=out/'state'
    assert samples(out/'samples.txt')==samples(ref/'samples.txt'),'stage 1 samples'
    assert strip(json.loads((out/'control.json').read_text()))==strip(json.loads((ref/'control.json').read_text())),'stage 1 control cells'
    print('stage 1 equal')
    nodes={'L':json.loads((ref/'left.json').read_text(encoding='utf8'))}
    for row in (ref/'determinant.jsonl').read_text(encoding='utf8').splitlines():
        v=json.loads(row)
        nodes[v['key']]=v
    assert len(nodes)==49
    hashes={(k,int(n)):(h,int(N)) for k,n,N,h in map(str.split,(ref/'rows.sha256').read_text().splitlines())}
    keys=['L','48'] if kind=='part' else list(nodes)
    levels=cells=0
    for key in keys:
        got=json.loads((state/f'node{key}.json').read_text(encoding='utf8'))
        assert strip(got)==strip(nodes[key]),'record '+key
        for v in got['levels']:
            assert digest(state,key,v['n'])==hashes[key,v['n']],('enclosures',key,v['n'])
            levels+=1
            cells+=v['N']
    print('records equal',len(keys),'levels',levels,'enclosures',cells)
    print('ALL EQUAL TO REFERENCE')
if __name__=='__main__':
    if sys.argv[1:] not in (['part'],['main']):sys.exit(__doc__)
    if not __debug__:sys.exit('assertions required')
    main(sys.argv[1])
