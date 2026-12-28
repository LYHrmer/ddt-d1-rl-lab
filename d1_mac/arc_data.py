"""Counterfactual rollouts. Deduplicate only when the return gate was never reached."""
import sys,json,time
from concurrent.futures import ProcessPoolExecutor
from .arc_policy import Arc,ROOT
from .arc_world import generate
from .orbit_trial import trial


def collect(row):
    trim='start' in row
    plans=[(i,-1,0) for i in (0,1)] if trim else [(0,a,b) for a in (3,4) for b in (0,1)]
    k=int(row['name'].startswith('chain'))
    if k:
        plans=[(0,a,b,1) for a in (3,4) for b in (0,2)]
    if 'probe' in row:
        plans=[(0,row['probe'],b) for b in (0,2)]
    runs=[]
    for plan in plans:
        if plan[2] and (len(runs[-1]['events'])<=k or 'tail' not in runs[-1]['events'][k]):
            continue
        r=trial(row,Arc(plan=plan))
        r['plan']=plan
        runs.append(r)
    assert len({str([a['state'] for a in r['approaches'][:1]]) for r in runs})==1
    if not trim:
        assert len({str([e['obs'] for e in r['events'][:k+1]]) for r in runs})==1
    return dict(scene=row,runs=runs)


if __name__=='__main__':
    part=sys.argv[1]
    assert part in ('trim','train','chain','tight')
    start=time.time()
    with ProcessPoolExecutor(int(sys.argv[2])) as pool,(ROOT/(part+'.jsonl')).open('w') as f:
        for i,g in enumerate(pool.map(collect,generate(part))):
            print(json.dumps(g,separators=(',',':'),allow_nan=False),file=f,flush=True)
            if i%4==0:
                print(i,round(time.time()-start,1),[r['state'] for r in g['runs']],flush=True)
