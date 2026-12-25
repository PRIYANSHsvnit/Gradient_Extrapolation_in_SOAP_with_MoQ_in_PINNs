import sys
from pathlib import Path
from paired_followup import *

F='P3_paper_soap_moq'
S='vyas_soap'
rates=[.003,.01,.02,.03,.05,.1]

def plan(n=10,steps=5000):
    def make(phase,arm,s,lr):
        return dict(phase=phase,key=f'{phase}|{arm}|{s}|{lr}',arm=arm,pde='burgers',seed=s,lr=lr,
                    K=20,steps=steps,mu=None,damping=.3 if arm==F else None,width=128,wc=20.,arch='mlp',
                    variant='F1' if arm==F else None,paper_kw={'precondition_frequency':1} if arm==F else None)
    jobs=[make('curve',F,s,lr) for s in range(610,610+n) for lr in (.003,.03,.05,.1)]
    for i in (1,2):
        jobs.extend([make(f'repeat{i}',F,s,.01) for s in range(610,610+min(n,2))])
        jobs.append(make(f'repeat{i}',S,610,.003))
        jobs.append(make(f'det{i}',F,610,.01))
    return jobs

def main(data,archive,out,n=10,steps=5000):
    checked(data,plan(n,steps))
    seeds=range(610,610+n)
    base=[r for r in archive+data if r['phase'] in ('V_confirm','curve') and r['seed'] in seeds]
    idx={(r['arm'],r['lr'],r['seed']):r for r in base}
    assert len(idx)==len(base)==8*n
    def group(a,lr):
        return [idx[a,lr,s] for s in seeds]
    def values(a,lr):
        return [score(r) for r in group(a,lr)]
    curve=[]; tests=[]; repeats=[]
    for lr in rates:
        g=group(F,lr)
        q,m,u=np.percentile(values(F,lr),[25,50,75])
        curve.append(dict(lr=lr,source={.01:'47A',.02:'49'}.get(lr,'51'),median=m,q1=q,q3=u,
                          failures=sum(not valid(r) for r in g),exceptions=sum(r['status']=='EXCEPTION' for r in g)))
        for a,b in [('adam',.0003),(S,.003)]:
            tests.append(dict(lr=lr,vs=a,**test(values(F,lr),values(a,b))))
    holm(tests)
    best=min(curve,key=lambda r:r['median'])['lr']
    for t in tests:
        t['optimistic_oracle']=t['lr']==best
    for a,lr,s,k in [(F,.01,s,'repeat') for s in range(610,610+min(n,2))]+[(S,.003,610,'repeat'),(F,.01,610,'det')]:
        x,y=sorted([r for r in data if r['phase'].startswith(k) and r['arm']==a and r['seed']==s],key=lambda r:r['phase'])
        z=idx[a,lr,s]
        def gap(a,b):
            return abs(math.log10(score(a)/score(b))) if valid(a) and valid(b) else None
        logs=[math.log10(score(r)) for r in group(a,lr) if valid(r)]
        repeats.append(dict(mode=k,arm=a,seed=s,first=x['rel_l2'],second=y['rel_l2'],archive=z['rel_l2'],
                       status1=x['status'],status2=y['status'],available=valid(x) and valid(y),
                       same=identical(x,y),same1_archive=identical(x,z),same2_archive=identical(y,z),
                       within_log_gap=gap(x,y),archive_gap1=gap(x,z),archive_gap2=gap(y,z),
                       across_log_iqr=np.ptp(np.percentile(logs,[25,75])) if logs else None))
    save(out,'curve',curve); save(out,'tests',tests); save(out,'repeats',repeats)
    beats=[r['lr'] for r in tests if r['vs']=='adam' and r['decision']=='lower']
    uniform=all(r['decision']=='higher' for r in tests if r['vs']==S)
    report=(f'Optimistic oracle lr {best} (selected on evaluation seeds). Rates beating Adam {beats}. '
            f'SOAP significantly better at every rate {uniform}. See tests.csv for adjusted comparisons. '
            'No detected advantage does not establish equality. Sessions differ across rates.')
    if steps!=5000: report='CPU plumbing check only. No scientific interpretation.'
    (Path(out)/'summary.md').write_text(report,encoding='utf8')
    print(report)

if __name__=='__main__':
    here=Path(__file__).resolve().parent
    main(rows(sys.argv[1]),rows(here/'archive51.jsonl'),here/'analysis_51')
