"""Report all variations and failures. Paired inference treats a mirror family as one unit."""
from collections import Counter
from .tack_eval import ROOT,read,digest,summary,save
from .tack_policy import initial,bids,utility,weights
from .reef_audit import sign_test


def describe(rows):
    events=[e for g in rows for e in g['runs']['tack']['events'] if 'k' in e]
    net=weights()
    changed=0
    for e in events:
        z=initial(e['obs'],e['pre'],e['a']-3)
        proposed=int(utility(bids(z,False,net),net['params'],'tack').argmax())
        changed+=int(proposed!=e['k'])
    return dict(routes=len(rows),joint=len(events),profiles=Counter(e['k'] for e in events),
                changed=changed,anticipated=sum(e['braking']>0 for e in events),
                wall_updates=sum(abs(e['correction'])>=.01 for e in events),
                replaced=sum(len(g['reused']) for g in rows),
                failed=[g['scene']['name'] for g in rows if not g['runs']['tack']['passed']],
                recovered=[g['scene']['name'] for g in rows if g['runs']['tack']['passed'] and not g['runs']['reef']['passed']],
                lost=[g['scene']['name'] for g in rows if not g['runs']['tack']['passed'] and g['runs']['reef']['passed']])


def audit():
    seal=digest()
    assert seal==read('lock')
    d,failures={},{}
    for part in ('history','legacy','dev','regress','last','blind','shift'):
        log=read(part)
        assert seal==log['weights']
        rows=log['rows']
        failures[part]=[dict(name=r['name'],policy=k,state=r['state'],end=r['end'],options=r['options'],contacts=g['contacts'][k])
                        for g in rows for k,r in g['runs'].items() if not r['passed']]
        d[part]=describe(rows)
    rows=read('blind')['rows']+read('shift')['rows']
    assert summary(rows)['tack']['passed']==read('combined')['tack']['passed']
    d['combined']=describe(rows)
    mapped=[dict(runs={('reef' if k=='tack' else 'previous' if k=='reef' else k):v for k,v in g['runs'].items()}) for g in rows]
    for k in rows[0]['runs']:
        p=sign_test(mapped,'previous' if k=='reef' else 'reef' if k=='tack' else k)
        both=sum(a['runs'][k]['passed'] and b['runs'][k]['passed'] for a,b in zip(rows[::2],rows[1::2]))
        d['combined'][k]=dict(p=p,both=both)
    save(ROOT/'audit.json',d)
    save(ROOT/'failures.json',failures)
    print('completed',d['regress']['failed'],d['combined']['failed'])


if __name__=='__main__':
    audit()
