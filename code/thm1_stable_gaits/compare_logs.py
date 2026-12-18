"""Compare every displayed field except named elapsed times, with optional project root."""
from pathlib import Path
import difflib, sys, re
here = Path(__file__).resolve().parent
number = r'\d+(?:\.\d+)?(?:[eE][+-]?\d+)?'
def clean(p):
    rows = p.read_text(encoding="utf-8").splitlines()
    for i, row in enumerate(rows):
        if p.name == 'check.txt':
            row = re.sub(r'^(\d+ )'+number+r'(?= \[)',r'\1TIME',row)
            row = re.sub(r'^(fixed wall |endpoint wall )'+number+'$',r'\1TIME',row)
            row = re.sub(r'^PASS wall CPU '+number+' '+number+'$', 'PASS wall CPU TIME TIME',row)
        elif p.name == 'build.txt' and i == len(rows)-1:
            row = re.sub(r'(?<=\] )'+number+'$', 'TIME',row)
        elif p.name == 'd5.txt' and i == len(rows)-1:
            row = re.sub('^'+number+'$', 'TIME',row)
        elif p.name in ('pair.txt','strip.txt','d4.txt'):
            row = re.sub(r' (wall|time|total) '+number+'$', r' \1 TIME',row)
        rows[i] = row
    return rows
bad = False
for d,old,names in [(here,'\u7a33\u5b9a\u6b65\u6001\u7248','versions build d4 d5 pair strip'),(here.parent/'thm1_join','R119','check')]:
    base = Path(sys.argv[1])/'work'/old/'logs' if len(sys.argv)>1 else d/'reference'
    for name in names.split():
        a,b = base/(name+'.txt'),d/'logs'/(name+'.txt')
        diff = list(difflib.unified_diff(clean(a),clean(b),str(a),str(b),lineterm=''))
        if diff:
            print(*diff,sep='\n')
            bad = True
        else:
            print(name,'MATCH')
sys.exit(int(bad))
