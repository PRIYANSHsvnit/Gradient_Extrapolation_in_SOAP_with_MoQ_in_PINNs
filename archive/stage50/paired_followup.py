"""Common inference and archive I/O for Stages 50 and 51."""
import csv, json, math, zipfile
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

def rows(path):
    path = Path(path)
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            with z.open('results.jsonl') as f:
                return [json.loads(line) for line in f if line.strip()]
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]

def save(folder, name, data):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / (name+'.csv')).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)

def valid(r):
    return r['status']=='OK' and math.isfinite(r['rel_l2']) and r['rel_l2']>0

def score(r):
    return r['rel_l2'] if valid(r) else 10.

def identical(a,b):
    return valid(a) and valid(b) and float(a['rel_l2']).hex()==float(b['rel_l2']).hex()

def test(x,y):
    assert len(x)==len(y)
    d = np.log10(x)-np.log10(y)
    d = d[np.isfinite(d)]
    nz = d[d!=0]
    # Twice the midranks are integers. Count all sign assignments exactly.
    ranks = (2*rankdata(abs(nz))).astype(int)
    pos = int(sum(ranks[nz>0]))
    tail = min(pos, int(sum(ranks))-pos)
    counts = [1]+[0]*tail
    for rank in ranks:
        for i in range(tail,int(rank)-1,-1):
            counts[i] += counts[i-rank]
    return dict(n=len(d),wins=int(sum(d<0)),ratio=10**float(d.mean()) if len(d) else math.nan,
                p=min(1.,2*sum(counts)/2**len(nz)))

def holm(group):
    prev = 0
    for i,r in enumerate(sorted(group,key=lambda r:r['p'])):
        prev = r['holm'] = min(1.,max(prev,(len(group)-i)*r['p']))
        r['decision'] = ('lower' if r['ratio']<1 else 'higher') if prev<=.05 else 'ns'

def checked(runs, expected):
    index = {r['key']:r for r in runs}
    assert len(index)==len(runs)==len(expected) and set(index)=={q['key'] for q in expected}, 'Missing, extra or duplicate runs'
    for q in expected:
        for field in q:
            assert index[q['key']].get(field)==q[field], (q['key'],field)
    return index
