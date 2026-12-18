"""Check critical radii, the shared box and the archived kernel."""
import json,re,sys,hashlib
from fractions import Fraction as Q
from decimal import Decimal as D
from pathlib import Path
here=Path(__file__).resolve().parents[1]; reg=here.parent/'R102'
def need(c,m):
    if not c: raise SystemExit('FAIL '+m)
def balls(p): return [(D(a),D(b)) for a,b in re.findall(r'\[(-?[\d.]+(?:e[+-]?\d+)?) \+/- ([\d.e+-]+)\]',p)]
def cert(path,n,zr,gr,g):
    L=path.read_text().splitlines()
    need(any(re.search(r'radius \S+ ok True',s) for s in L),'certificate not ok')
    z=[b for s in L if s.startswith('stride') for b in balls(s)]
    need(len(z)==3*n and all(0<=r<=D(zr) for _,r in z),'coordinate radius')
    c=balls([s for s in L if s.startswith('gamma*')][0])[0]
    need(c[0]==D(g) and c[1]<=D(gr),'slope')
    print(path.name,'max coordinate radius',max(r for _,r in z),'slope radius',c[1],'allowed',zr,gr)
src=(here/'code/model.py').read_text(encoding='utf-8-sig')
pr=(reg/'code/proof.py').read_text(encoding='utf-8-sig')
g4=re.search(r"g0=A\('([\d.]+)'\)",src)[1]; g8=re.search(r"g=A\('([\d.]+)'\)\+A\(0,'1e-39'\)",pr)[1]
cert(here/'snapshot/p4code/runs/crit4_output.txt',4,'1e-23','1e-23',g4)
cert(reg/'snapshot/code/crit8_hp_output.txt',8,'1e-26','1e-39',g8)
# the half box recomputed for the birth join is literally the first certified regular box
a=json.load(open(here/'logs/ends.json')); a=a.get('regular') or a['data']['regular']
b=json.load(open(reg/'logs/run-3e-5/full/20937307397897668-20937307677132931.json'))
for k in ('lo','hi','left','right','K','lip','jury'): need(k in a and a[k]==b[k],'first regular box differs: '+k)
print('first regular box identical incl. uniqueness/root faces')
files=list((reg/'logs/run-3e-5/full').glob('*.json'))
need(files,'missing regular certificates')
for p in ('proof.py','pw.py','jets.py'):
    need(hashlib.sha256((reg/'code'/p).read_bytes()).digest()==hashlib.sha256((here/'snapshot/r102_code'/p).read_bytes()).digest(),'kernel differs '+p)
print('kernel matches snapshot by SHA-256,',len(files),'files')
print('PASS')
