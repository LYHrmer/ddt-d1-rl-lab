"""Explore recovery onset on the three hardest development ramps; keep the full-set gate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import numpy as np
from .effect_cases import HARD,GUARDS,archive,save,ROOT
from .grip_effect import SPAN,ENTRY,FIELDS,VERSION
from .select_effect import stats
from .train_effect import rollout

SEED=492713
FOCUS=['NL30','V12','NL26']


def main(args):
    src=archive()
    dev={c['name']:c for c in json.loads((args.work/'development.json').read_text())}
    # Both early search and the extension exclude the subsequent new validation seeds.
    first=json.loads((args.work/'screen.json').read_text())[:8]
    if len(first)!=8:raise ValueError('Need initial screen')
    rng=np.random.default_rng(SEED)
    pop=[]
    for j in range(48):
        w=first[j%len(first)]['action']
        entry=rng.uniform(-1.,1.,3)*SPAN
        if j<8:entry=np.array([.03,0.,0.])
        pop.append(dict(action=[*w,*entry.tolist()],parent=j%8,results={}))
    def evaluate(candidates,keys,all_keys):
        jobs=[(src[k],c['action']) for c in candidates for k in keys]
        stream=iter(pool.map(rollout,jobs))
        for c in candidates:
            c['results'].update({k:next(stream) for k in keys})
            if all_keys:c['stats']=stats(c['results'],HARD,dev)
            else:c['initial']=sum(v['reward'] for v in c['results'].values())
    with ProcessPoolExecutor(args.workers) as pool:
        evaluate(pop,FOCUS,False)
        print('saved',[(k,sum(c['results'][k]['passed'] for c in pop)) for k in FOCUS],flush=True)
        top=sorted(pop,key=lambda r:-r['initial'])[:8]
        evaluate(top,[k for k in HARD+GUARDS if k not in FOCUS],True)
        ranked=sorted(top,key=lambda r:-r['stats']['score'])[:2]
        for r in ranked:print('shortlist',r['stats'],flush=True)
        evaluate(ranked,[k for k in src if k not in HARD+GUARDS],True)
    for _ in range(240):
        if (ROOT/'selection.json').exists() and (ROOT/'policy.json').exists():break
        time.sleep(2)
    screen=json.loads((ROOT/'selection.json').read_text())
    chosen=max(screen['final'],key=lambda r:r['stats']['score'])
    winner=max([chosen,*ranked],key=lambda c:c['stats']['score'])
    if 'epoch' in winner:
        w=screen['screen'][winner['epoch']]['action']
        features=FIELDS
    else:
        w=winner['action']
        features=FIELDS+ENTRY
    policy=dict(version=VERSION,features=features,action=w,probe=json.loads((ROOT/'probes.json').read_text())['model'])
    save(ROOT/'refinement.json',dict(seed=SEED,candidates=pop,base=chosen['stats'],
                                     selected=winner['stats'],action=w))
    save(ROOT/'policy.json',policy)
    print('locked',len(w),winner['stats'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=3)
    main(p.parse_args())
