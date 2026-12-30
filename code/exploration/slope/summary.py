import csv
from collections import Counter
loss=list(csv.DictReader(open('first_loss.csv')))
gridrows=list(csv.DictReader(open('margins.csv')))
pieces=gridrows[15:]
print('events',len(loss),Counter(r['event'] for r in loss))
print('comparison b',sum(bool(r['diff']) for r in loss),max(abs(float(r['diff'] or 0)) for r in loss))
print('width proxy q10',float(loss[0]['gamma'])-float(loss[1]['gamma']))
print('pieces',len(pieces),'strong misses',sum(r['N']=='0' for r in pieces),'weak steps',Counter(r['weakN'] for r in pieces),'cells',sum(int(r['cells']) for r in pieces))
print('budget settings: historical v2_sets seconds 497.6687083244324 workers 4 evaluations 27594; scan n=64..4096 error factors 1.15 1.05 1.1 angle pad 1e-6 central .047 .063 Nmax 80; fixed DOP853 .08 adaptive 2e-13')
