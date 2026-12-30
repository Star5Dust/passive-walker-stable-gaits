"""Run before reproducing, optionally with the root of a second distribution copy as argument."""
from pathlib import Path
from hashlib import sha256
import sys
base=Path(__file__).resolve().parent
def sha(p):
    return sha256(p.read_bytes()).hexdigest() if p.is_file() else 'missing'
seen=set()
bad=[]
same=0
for row in (base/'MANIFEST.txt').read_text(encoding='utf-8').splitlines():
    name,source,digest,flag=row.split('\t')
    if name in seen or sha(base/name)!=digest:bad.append(name)
    seen.add(name)
    if flag=='unchanged':
        same+=1
        if len(sys.argv)>1 and sha(Path(sys.argv[1])/name)!=digest:bad.append('source '+name)
actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()
        and p!=base/'MANIFEST.txt'}
bad.extend(sorted(actual^seen))
if bad:sys.exit('\n'.join(bad))
print('PASS',len(seen),'files,',same,'unchanged', 'compared to sources' if len(sys.argv)>1 else 'in manifest')
