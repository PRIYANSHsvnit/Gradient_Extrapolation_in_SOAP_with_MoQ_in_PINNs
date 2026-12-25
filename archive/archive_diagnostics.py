"""Descriptive checks only, based on existing Stage 42, 47A and 49 data."""
import itertools,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/"stage50"))
from paired_followup import *
from stage50.stage50_analysis import cells,P,X
root=Path(__file__).resolve().parent
g={}
with (root/'stage42/results.jsonl').open() as f:
    for line in f:
        r=json.loads(line)
        if r['phase']=='D_mu_lr':
            g[r['pde'],r['mu'],r['lr'],r['seed']]=r
summary=[]
for p,m,l in cells:
    stats=[]
    for s in range(400,410):
        a,b=g[p,m,l,s],g[p,None,l,s]
        assert valid(a) and valid(b)
        def late(r):
            return [t for t in r['telemetry'] if t['step']>1000 and t['batch_boundary']==0]
        def step(r):
            return np.median([t['update_norm']/l for t in late(r)])
        ts=late(a)
        stats.append([np.median([t['cos_lag1'] for t in ts]),np.median([t['moq_norm_ratio'] for t in ts]),
                      step(a)/step(b),score(a)/score(b)])
    cos,norm,step_ratio,err=np.array(stats).T
    geo=lambda x: float(np.exp(np.log(x).mean()))
    summary.append(dict(pde=p,mu=m,lr=l,median_cos=np.median(cos),median_norm_gain=np.median(norm),
                        geo_step_ratio=geo(step_ratio),shorter=sum(step_ratio<1),geo_error_ratio=geo(err)))
save(Path(sys.argv[1])/'stage50','geometry',summary)

old=rows(root/'stage49/archived_47a_burgers.jsonl')
new=rows(root/'stage49/results.jsonl')
tuning={(r['lr'],r['seed']):score(r) for r in old+new if r['phase']=='T_tune'}
assert len(tuning)==24
grid=sorted({l for l,s in tuning})
checks=[]
for seeds in [(600,601,602),*itertools.combinations(range(600,603),2)]:
    def loss(l):
        return np.median([np.log10(tuning[l,s]) for s in seeds])
    lr=min(grid,key=loss)
    checks.append(dict(seeds=str(seeds),selected=lr,median_log10=loss(lr)))
save(Path(sys.argv[1])/'stage51','selection_sensitivity',checks)
idx={(r['arm'],r['lr'],r['seed']):score(r) for r in old+new if r['phase']=='V_confirm'}
def vector(a,l):
    return [idx[a,l,s] for s in range(610,620)]
existing=[]
for lr in [.01,.02]:
    x=vector('P3_paper_soap_moq',lr)
    q,m,u=np.percentile(x,[25,50,75])
    for a,l in [('adam',.0003),('vyas_soap',.003)]:
        existing.append(dict(lr=lr,median=m,q1=q,q3=u,vs=a,**test(x,vector(a,l))))
holm(existing)
save(Path(sys.argv[1])/'stage51','archived_only',existing)
