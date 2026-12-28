"""Post-lock audit. No filtering of failed runs or duplicate mirror outcomes."""
from collections import Counter
from .sail_eval import ROOT,read,digest,save


def sign_test(rows,other):
    # Exact two-sided sign-flip test using integer pair-level differences.
    d=Counter({0:1})
    for i in range(0,len(rows),2):
        shift=sum(int(g['runs']['sail']['passed'])-int(g['runs'][other]['passed']) for g in rows[i:i+2])
        if shift:
            new=Counter()
            for x,n in d.items():
                new[x+shift]+=n
                new[x-shift]+=n
            d=new
    return d


def report():
    locked=digest()
    assert read('lock')==locked
    failures={}
    allrows=[]
    for split in ('history','legacy','dev','blind','shift'):
        dataset=read(split)
        assert dataset['weights']==locked
        rows=dataset['rows']
        if split in ('blind','shift'):
            allrows+=rows
        failures[split]=[dict(name=g['scene']['name'],arm=k,options=r['options'],state=r['state'],
                              x=r['end']['x'],seconds=r['end']['t'],y=r['y'])
                         for g in rows for k,r in g['runs'].items() if not r['passed']]
    save(ROOT/'failures.json',failures)
    summary={}
    for arm,stats in read('combined').items():
        hist=sign_test(allrows,arm)
        delta=stats['wins']-stats['losses']
        p=sum(n for x,n in hist.items() if abs(x)>=abs(delta))/sum(hist.values())
        summary[arm]=dict(p_two_sided=p,net_wins=delta)
    for arm in allrows[0]['runs']:
        runs=[g['runs'][arm] for g in allrows]
        summary[arm].update(mirrors_both=sum(a['passed'] and b['passed'] for a,b in zip(runs[::2],runs[1::2])),
                            reintegrated=sum(arm not in g['reused'] for g in allrows))
    save(ROOT/'audit.json',summary)
    print(summary)


if __name__=='__main__':
    report()
