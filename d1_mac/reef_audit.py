"""Post-lock crossover accounting. Never filter a failed member of a pair."""
from collections import Counter
from .reef_eval import ROOT,digest,read,save,old


def sign_test(rows,key):
    dist=Counter({0:1})
    total=0
    for i in range(0,len(rows),2):
        delta=sum(int(g['runs']['reef']['passed'])-int(g['runs'][key]['passed']) for g in rows[i:i+2])
        total+=delta
        if delta:
            out=Counter()
            for x,n in dist.items():
                out[x+delta]+=n
                out[x-delta]+=n
            dist=out
    return sum(n for x,n in dist.items() if abs(x)>=abs(total))/sum(dist.values())


def report():
    frozen=digest()
    assert frozen==read('lock')
    failures={}
    audit={}
    for part in ('history','legacy','dev','regress','blind','shift'):
        data=read(part)
        assert data['weights']==frozen
        rows=data['rows']
        failures[part]=[dict(name=r['name'],arm=k,state=r['state'],end=r['end'],actions=r['options'],
                             contacts=g['contacts'][k])
                        for g in rows for k,r in g['runs'].items() if not r['passed']]
        audit[part]=dict(reintegrated=sum(len(g['runs'])-len(g['reused'])-int(part in ('history','legacy','regress'))
                                        for g in rows),routes=len(rows))
    previous=read('regress')['rows']
    for tag,predicate in [
        ('all',lambda g:True),
        ('camera',lambda g:g['contacts']['sail'] and g['contacts']['sail'][0]['link']=='d435'),
        ('wall',lambda g:g['contacts']['sail'] and g['contacts']['sail'][0]['kind']=='wall')]:
        cases=[g for g in previous if predicate(g) and not g['runs']['sail']['passed']]
        audit['regress'][tag]=dict(n=len(cases),recovered=sum(g['runs']['reef']['passed'] for g in cases))
    audit['regress']['lost']=[g['scene']['name'] for g in previous if g['runs']['sail']['passed'] and not g['runs']['reef']['passed']]
    assert audit['regress']['all']['n']==len(old('diagnosis')['cases'])==70
    combined=read('blind')['rows']+read('shift')['rows']
    audit['combined']={}
    for key in combined[0]['runs']:
        profiles=Counter(e.get('profile') for g in combined for e in g['runs'][key]['events'] if e.get('profile') is not None)
        runs=[g['runs'][key] for g in combined]
        audit['combined'][key]=dict(p=sign_test(combined,key),profiles=profiles,
            both=sum(a['passed'] and b['passed'] for a,b in zip(runs[::2],runs[1::2])))
    save(ROOT/'failures.json',failures)
    save(ROOT/'audit.json',audit)
    print(audit['regress'],audit['combined']['reef'])


if __name__=='__main__':
    report()
