import sys
from pathlib import Path
from paired_followup import *

cells=[('helmholtz',.25,.01),('helmholtz',.5,.003),('kovasznay',.25,.001),
       ('allen_cahn',.85,.01),('allen_cahn',.85,.001),('poisson',.25,.0003),('kovasznay',.25,.0003)]
P,X,M,V,G='vyas_soap','vyas_soap_moq','Ext-m','Ext-v','factors'
arms=[P,X,M,V,G]

def plan(ids,n=10,steps=5000):
    return [dict(key=f'cell{i}|{a}|{s}',phase=f'cell{i}',arm=a,pde=pde,mu=None if a==P else mu,
                 lr=lr,seed=s,K=20,damping=None,width=128,arch='mlp',wc=20.,steps=steps)
            for i in ids for pde,mu,lr in [cells[i]] for s in range(400,400+n) for a in arms]

def main(data,archive,out,ids=range(7),n=10,steps=5000):
    idx=checked(data,plan(ids,n,steps))
    old={(r['pde'],r['mu'],r['lr'],r['arm'],r['seed']):r for r in archive}
    replay=[]; detail=[]; tests=[]
    for i in ids:
        pde,mu,lr=cells[i]
        meta=dict(cell=i,pde=pde,mu=mu,lr=lr)
        values={}
        for a in arms:
            errors=[]; lengths=[]
            for s in range(400,400+n):
                r=idx[f'cell{i}|{a}|{s}']
                if a in (P,X):
                    z=old[pde,r['mu'],lr,a,s]
                    replay.append(dict(**meta,arm=a,seed=s,current=r['rel_l2'],archived=z['rel_l2'],same=identical(r,z)))
                updates=[t['update_norm']/lr for t in r.get('telemetry',[]) if t['step']>(1000 if steps==5000 else 5)
                         and not t['batch_boundary']]
                length=np.median(updates) if valid(r) and updates else math.nan
                if length<=0: length=math.nan
                errors.append(score(r)); lengths.append(length)
                detail.append(dict(**meta,arm=a,seed=s,status=r['status'],error=score(r),step=length))
            values[a]=dict(error=errors,step=lengths)
        for metric in ('error','step'):
            for a,b in [(a,P) for a in arms[1:]]+[(a,b) for a in (M,V) for b in (X,G)]:
                tests.append(dict(**meta,metric=metric,arm=a,reference=b,**test(values[a][metric],values[b][metric])))
    save(out,'runs',detail); save(out,'replay',replay)
    if len(ids)!=7:
        save(out,'unadjusted_partial',tests)
        print('Partial only. Combine both archives for decisions.')
        return
    secondary=[t for t in tests if t['cell']==6]
    holm(secondary)
    save(out,'secondary',secondary)
    tests=[t for t in tests if t['cell']!=6]
    for key in {(t['metric'],t['arm'],t['reference']) for t in tests}:
        holm([t for t in tests if (t['metric'],t['arm'],t['reference'])==key])
    save(out,'contrasts',tests)
    decisions=[]
    for i in range(6):
        d={(r['metric'],r['arm'],r['reference']):r for r in tests if r['cell']==i}
        complete=all(t['n']==n for t in d.values())
        def lower(metric,a,b=P):
            return d[metric,a,b]['decision']=='lower'
        def retention(a):
            x=d['step',X,P]['ratio']
            return math.log(d['step',a,P]['ratio'])/math.log(x) if complete and x<1 else math.nan
        h1=complete and lower('step',X) and retention(V)>=.5 and retention(M)<.5 and lower('step',V,G)
        h2=(complete and lower('error',X) and lower('error',M) and lower('error',M,G)
            and d['error',V,X]['decision']=='higher' and d['error',M,X]['decision']=='ns')
        decisions.append(dict(cell=i,complete=complete,retained_v=retention(V),retained_m=retention(M),
                              H1=h1,H2=h2 if i<3 else None))
    save(out,'decisions',decisions)
    report=(f"H1 supported in {sum(r['H1'] for r in decisions)}/6 cells (requires 4). "
            f"H2 cross-PDE support {decisions[2]['H2'] and any(r['H2'] for r in decisions[:2])}. "
            "Selected settings only. Nonsignificance does not demonstrate equivalence.")
    if steps!=5000: report='CPU plumbing check only. No scientific interpretation.'
    (Path(out)/'summary.md').write_text(report,encoding='utf8')
    print(report)

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    main(rows(sys.argv[1])+rows(sys.argv[2]),rows(here/'archive50.jsonl'),here/'analysis_50')
