"""Additional policy and ablation audit. Test outcomes are never selection inputs."""
from collections import Counter
from .tack_trim_eval import ROOT,digest,read,base,save
from .tack_audit import describe,sign_test


def audit():
    snap=digest()
    assert snap==read('lock') and snap['base']==base('lock')
    out,failures={},{}
    for split in ('dev','history','legacy','regress','last','blind','shift'):
        log=read(split)
        assert log['weights']==snap
        rows=log['rows']
        failures[split]=[dict(name=r['name'],policy=k,state=r['state'],end=r['end'],options=r['options'],contacts=g['contacts'][k])
                         for g in rows for k,r in g['runs'].items() if not r['passed']]
        out[split]=describe(rows)
        out[split]['changes']={mode:sum(mode not in g['reused'] for g in rows)
                               for mode in rows[0]['runs'] if mode not in ('first','reef')}
    rows=read('blind')['rows']+read('shift')['rows']
    out['combined']=describe(rows)
    out['combined']['trim']=Counter(e['trim'] for g in rows for e in g['runs']['tack']['events'] if e.get('trim'))
    mapped=[dict(runs={('reef' if k=='tack' else 'previous' if k=='reef' else k):v for k,v in g['runs'].items()}) for g in rows]
    for k in rows[0]['runs']:
        p=sign_test(mapped,'previous' if k=='reef' else 'reef' if k=='tack' else k)
        both=sum(a['runs'][k]['passed'] and b['runs'][k]['passed'] for a,b in zip(rows[::2],rows[1::2]))
        out['combined'][k]=dict(p=p,both=both)
    save(ROOT/'failures.json',failures)
    save(ROOT/'audit.json',out)
    print('trim report',out['combined']['trim'])


if __name__=='__main__':
    audit()
