"""Offline only. python PCBA_BEDROC_check.py A243_R7g13_LIT_PCBA_core.zip per_target_PCBA.csv"""
import csv,sys,io,zipfile,hashlib
from pathlib import Path
import numpy as np
archive,table=map(Path,sys.argv[1:])
def require(test):
    if not test: raise ValueError('Input or metric inconsistency')
with table.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
require(len(rows)==len(set(x['target_id'] for x in rows))==15)
out=[]
with zipfile.ZipFile(archive) as z:
    for r in rows:
        key=r['target_id']
        def get(name):
            return np.load(io.BytesIO(z.read('R7g13/targets/'+key+'/saved_'+name+'.npy')),allow_pickle=False).reshape(-1)
        y=get('labels')
        p=get('preds').astype(np.float64)
        n=len(y); a=int(y.sum())
        require(n==len(p)==int(r['n_total']) and 0<a==int(r['n_actives'])<n and np.isfinite(p).all() and np.isin(y,[0,1]).all())
        weights=np.exp((-80.5/n)*np.arange(1,n+1,dtype=np.float64))
        low=weights[-a:].sum();high=weights[:a].sum()
        def score(order):
            return (weights[y[order]==1].sum()-low)/(high-low)
        worst=score(np.lexsort((y,-p)))
        best=score(np.lexsort((-y.astype(int),-p)))
        given=float(r['bedroc'])
        require(worst-1e-11<=given<=best+1e-11)
        out.append([key,n,a,given,worst,best])
with open('PCBA_BEDROC_bounds.csv','x',newline='') as f:
    w=csv.writer(f);w.writerow(['target','ligands','active','reported','min_over_ties','max_over_ties']);w.writerows(out)
for file in [archive,table]:print(file.name,hashlib.sha256(file.read_bytes()).hexdigest())
print('Totals',sum(x[1] for x in out),sum(x[2] for x in out))
print('Reported, min, max:',np.mean([x[3:] for x in out],axis=0).tolist())
print('Targets with mixed-label ties',sum(x[5]>x[4] for x in out))
