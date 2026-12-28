"""Screen policies against former losses and representative guard episodes only."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .grip_feedback import VERSION,ROOT,FIELDS
from .train_feedback import trial,history
from .refine_feedback import TARGET,GUARDS,EXTRA
from .select_phase import save


def evaluate(pool,rows,labels,candidates):
    tests=[(rows[k],c['action']) for c in candidates for k in labels if k not in c['results']]
    stream=iter(pool.map(trial,tests))
    for cand in candidates:
        result=cand['results']
        for k in labels:
            if k not in result:result[k]=next(stream)
        outcomes=[result[k] for k in labels]
        def active(r):
            return r['passed'] and r['active']==4
        # Prefer retaining solved cases. Scores for an episode that did
        # not finish never benefit from its shorter speed trace.
        def score(k):
            r=result[k]
            prev=rows[k]['current']
            if not r['passed']:
                return -220. if prev['passed'] else -65.
            return (87.+15*active(r)+3*r['active']-100*r['rmse']-.16*r['pitch']
                    -.017*r['caps']-.75*r['entries']-2*max(0,r['entries']-5)**1.3)
        passed=sum(r['passed'] for r in outcomes)
        priority=TARGET+GUARDS
        focus=sum(result[k]['passed'] for k in priority)
        cand['stats']=dict(n=len(labels),passed=passed,active4=sum(active(r) for r in outcomes),
            focus=focus,focus4=sum(active(result[k]) for k in priority),
            reentry=sum(r['reentries']>0 for r in outcomes),
            exits=sum(r['exits'] for r in outcomes),entries=sum(r['entries'] for r in outcomes),
            score=sum(score(k)*(3 if k in priority else 1) for k in labels))
    return sorted(candidates,key=lambda c:(c['stats']['focus'],c['stats']['score']),reverse=True)


def screen(work,workers):
    rows=history()
    rng=np.random.default_rng(872102)
    stages=json.loads((ROOT/'refinement.json').read_text())['epochs']
    candidates=[]
    for n,e in enumerate(stages):
        elite=0
        for j,r in enumerate(e['records']):
            if not all(v['passed'] for v in r['runs'][:2]):continue
            candidates.append(dict(generation=n,rank=j,action=r['action'],
                                   results=dict(zip(e['cases'],r['runs'],strict=True))))
            elite+=1
            if elite==2:break
    guards=[k for k,c in rows.items() if k not in TARGET+GUARDS and c['current']['passed']]
    rng.shuffle(guards)
    small=TARGET+GUARDS+EXTRA+guards[:8]
    # Include all historical regressions and a separate success sample
    # so selecting on a handful of repaired episodes cannot hide new losses.
    previous_loss=[k for k,c in rows.items() if c['previous']['passed'] and not c['current']['passed']]
    repairs=[k for k,c in rows.items() if c['current']['passed'] and not c['previous']['passed']]
    other=[k for k,c in rows.items() if not c['current']['passed'] and k not in previous_loss]
    rng.shuffle(other)
    large=list(dict.fromkeys(small+previous_loss+repairs+other[:12]+guards[8:88]))
    with ProcessPoolExecutor(workers) as pool:
        first=evaluate(pool,rows,small,candidates)
        save(work/'screen.json',first)
        print('screen',len(first),first[0]['stats'],flush=True)
        short=[dict(generation=c['generation'],rank=c['rank'],stats=c['stats']) for c in first]
        final=evaluate(pool,rows,large,first[:4])
    chosen=final[0]
    save(ROOT/'selection.json',dict(cases=large,screen=short,final=final))
    save(ROOT/'policy.json',dict(version=VERSION,features=FIELDS,action=chosen['action'],
                                  generation=chosen['generation'],rank=chosen['rank']))
    print('locked',chosen['generation'],chosen['rank'],chosen['stats'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=7)
    a=p.parse_args()
    screen(a.work,a.workers)
