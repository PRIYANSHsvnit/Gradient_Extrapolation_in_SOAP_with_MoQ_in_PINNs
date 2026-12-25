"""Retrospective archive synthesis. Run on the decompressed archive."""
import sys,json
from pathlib import Path
from collections import defaultdict
here=Path(__file__).resolve().parent
root=here.parent
sys.path.insert(0,str(root))
from paired_followup import *
P='vyas_soap'
X=P+'_moq'
groups=defaultdict(dict)
for stage,sub,phases in [('39','','B_main'),('40','_40','T_tune V_confirm'),('42','','D_mu_lr'),
                         ('44','','M_main'),('47','_47b','M_main'),('47','_47a','T_tune V_confirm')]:
    with (root/('stage'+(sub[1:] if stage=='47' else stage))/'results.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            if r['phase'] not in phases.split() or r['arm'] not in (P,X): continue
            if r['steps']!=5000 or r['K']!=20 or r.get('width',128)!=128 or r.get('wc',20)!=20 or r.get('arch','mlp')!='mlp':continue
            p,s,a=r['pde'],r['seed'],r['arm']
            if p=='kovasznay01':continue  # different domain and primary outcome
            lr=r.get('lr') or .001
            mu=r.get('mu') or .85
            keys=[]
            if r['phase']=='V_confirm':
                keys.append(('tuned',p,s,None,None))
            elif lr==.001 and mu==.85 and not (stage=='42' and p in ('burgers','kovasznay')):
                keys.append(('fixed',p,s,lr,mu))
            if stage=='42':
                for m in ([mu] if a==X else ([.25] if p in ('burgers','kovasznay') else [.25,.5,.85])):
                    keys.append(('surface',p,s,lr,m))
            for k in keys:
                assert a not in groups[k], k
                groups[k][a]=(score(r),lr,r['key'],r['phase'],r['status'])
pairs=[]
for (kind,p,s,lr,m),g in sorted(groups.items()):
    assert set(g)=={P,X},(kind,p,s,g)
    x,y=g[X],g[P]
    pairs.append(dict(kind=kind,pde=p,seed=s,cohort=s//10*10,mu=m,lr_ext=x[1],lr_plain=y[1],
                      ext=x[0],plain=y[0],phase=x[3],ext_key=x[2],plain_key=y[2],ext_status=x[4],plain_status=y[4]))
out=Path(sys.argv[1])
save(out,'pairs',pairs)
def summary(kind,fields,exclude=False):
    d=defaultdict(list)
    for r in pairs:
        if r['kind']==kind and not(exclude and r['phase']=='T_tune'):
            d[tuple(r[k] for k in fields)].append(r)
    ans=[]
    for k,v in sorted(d.items()):
        assert len(set(t['seed'] for t in v))==len(v)
        ans.append(dict(zip(fields,k),**test([t['ext'] for t in v],[t['plain'] for t in v])))
    return ans
for name,kind,fields in [('fixed','fixed',['pde']),('no_tuning','fixed',['pde']),('tuned','tuned',['pde']),
                         ('cohorts','fixed',['pde','cohort']),('surface','surface',['pde','lr_ext','mu'])]:
    result=summary(kind,fields,name=='no_tuning')
    if name=='surface':
        assert len(result)==44
        for p,lr in {(r['pde'],r['lr_ext']) for r in result}:
            holm([r for r in result if (r['pde'],r['lr_ext'])==(p,lr)])
    elif name!='cohorts':
        assert len(result)==5
        holm(result)
    save(out,name,result)
    if len(result)==5: print(name,*result,sep='\n')

# Seven manuscript cohorts. Average log ratios within each seed before testing.
table=defaultdict(dict)
for r in pairs:
    c=r['cohort']
    if r['kind']=='tuned' or (r['kind']=='fixed' and c in (100,500)):
        table[r['pde'],c,r['seed']]['ratio']=r['ext']/r['plain']
for src in ['47a','47c']:
    folder=root/('stage'+src)
    with next(folder.rglob('results.jsonl')).open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            if r['arm'] not in (P,X): continue
            if src=='47a':
                if r['pde']!='kovasznay01' or r['phase']!='V_confirm':continue
                r['rel_l2']=r['joint_uvp_l2']
                setting=610
            else:
                if r['phase']!='M_main':continue
                setting='ff' if r['arch']=='ff' else str(int(r['wc']))
                assert setting in ('ff','1','100')
            k=(r['pde'].replace('kovasznay01','kovasznay'),setting,r['seed'])
            assert r['arm'] not in table[k]
            table[k][r['arm']]=score(r)
assert len(table)==330
bycell=defaultdict(list)
for (p,c,s),g in table.items():
    bycell[p,c].append(g['ratio'] if 'ratio' in g else g[X]/g[P])
with (here/'ext_vs_soap_summary.csv').open() as f:
    ref=list(csv.DictReader(f))
assert len(ref)==len(bycell)==33
for row in ref:
    c=[100 if '100--109' in row['cohort'] else 500,300,'ff','1','100',610]
    label=next(j for j,prefix in enumerate(('lr ','Tuned','Fourier','Constraint weight $w_c=1$','Constraint weight $w_c=100$','Reconstruction')) if row['cohort'].startswith(prefix))
    v=bycell[row['pde'],c[label]]
    assert len(v)==10 and sum(x<1 for x in v)==int(row['wins']) and np.isclose(np.exp(np.mean(np.log(v))),float(row['ratio'])),row
for filename,exclude in [('seven_cohorts',False),('same_domain',True)]:
    clusters=defaultdict(list)
    for (p,c,s),g in table.items():
        if exclude and p=='kovasznay' and c==610:continue
        clusters[p,s].append(g['ratio'] if 'ratio' in g else g[X]/g[P])
    report=[]
    for p in sorted(set(p for p,s in clusters)):
        logs=[np.mean(np.log10(v)) for (name,s),v in clusters.items() if name==p]
        report.append(dict(pde=p,**test(10**np.array(logs),np.ones(len(logs)))))
    holm(report)
    save(out,filename,report)

