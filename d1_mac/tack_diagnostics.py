"""Post-freeze diagnostics on the four historical failures only. No fitting."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .tack_trim_eval import read,digest,save,ROOT,trial
from .tack_trim import Trim,CAPS,ACTIONS


def check(job):
    scene,side,k=job
    def one(i):
        a=Trim(force=i)
        a.forced=(side,k)
        r=trial(scene,a)
        e=next(e for e in r['events'] if e.get('joint'))
        assert e['a']==side+3 and e['k']==k
        return dict(arm=i,state=r['state'],end=r['end'],tail=e.get('tail'),switch=e.get('switch'))
    a=one(0)
    runs=[a]+([one(i) for i in range(1,len(CAPS))] if a['tail'] else [])
    assert all(r['tail']==a['tail'] and r['switch']==a['switch'] for r in runs)
    return dict(name=scene['name'],side=side,k=k,runs=runs)


def main():
    snap=digest()
    assert snap==read('lock')==read('regress')['weights']
    failures=[g for g in read('regress')['rows'] if not g['runs']['tack']['passed']]
    jobs=[(g['scene'],side,k) for g in failures for side in (0,1) for k in range(len(ACTIONS))]
    with ProcessPoolExecutor(3) as pool:
        rows=[]
        for item in pool.map(check,jobs):
            rows.append(item)
            print(item['name'],item['side'],item['k'],[r['state'] for r in item['runs']],flush=True)
    totals={}
    for g in failures:
        name=g['scene']['name']
        runs=[(a['side'],a['k'],r) for a in rows if a['name']==name for r in a['runs']]
        e=next(e for e in g['runs']['tack']['events'] if e.get('joint'))
        key=(e['a']-3,e['k'],e.get('trim',0))
        match=next(r for s,k,r in runs if (s,k,r['arm'])==key)
        assert match['end']==g['runs']['tack']['end'] and match['state']==g['runs']['tack']['state']
        totals[name]=dict(states=Counter(r['state'] for _,_,r in runs),
                          wins=[[s,k,r['arm']] for s,k,r in runs if r['state']=='finish'],
                          chosen=key)
    assert snap==digest()
    save(ROOT/'diagnostics.json',dict(weights=snap,totals=totals,rows=rows))


if __name__=='__main__':
    main()
