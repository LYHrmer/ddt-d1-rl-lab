"""Causal reconstruction of missed triggers on the frozen Prism reference."""
from concurrent.futures import ProcessPoolExecutor
from . import prism_eval
from pathlib import Path
import json


def diagnose(row):
    r=row['runs']['prism']
    logs=[]
    def trace(s,a,first):
        if not first:return
        update=a.update
        def step(view,pos,v,rot,gyro,q,rate):
            t=a.tick
            old=a.phase
            n=len(a.events)
            u=update(view,pos,v,rot,gyro,q,rate)
            if (view or t%3==0 or a.reason or old>=0 and a.phase<0) and not a.braking>1:
                logs.append(dict(t=t*.02,f=float(old),n=n,v=v,view=view,up=rot[8],reason=a.reason,
                    preview=len(a.preview),seen=len(a.seen),verified=bool(a.verified),heading=float(rot[3])))
            return u
        a.update=step
    assert prism_eval.simulate(row['scene'],'prism',trace)==r
    j=r['contacts'][0][0]
    since=r['actions'][-1]['t']+.41 if j else 0.
    recent=[x for x in logs if x['t']>=since]
    far=[x for x in recent if x['view'] and 1.75<x['view']['distance']<3.65]
    return dict(name=row['scene']['name'],bar=j,hit=r['contacts'],reason=r['reason'],finish=r['end']['t'],
                since=since,far=far,history=recent)


if __name__=='__main__':
    rows=[r for k in ('test','stress') for r in prism_eval.read(k)['rows']
          if r['runs']['prism']['contacts'] and r['runs']['prism']['contacts'][0][0]>=len(r['runs']['prism']['actions'])]
    assert len(rows)==15
    with ProcessPoolExecutor(4) as pool:trials=list(pool.map(diagnose,rows))
    (Path(__file__).parent/'results/span/diagnosis.json').write_text(json.dumps(trials,allow_nan=False,separators=(',',':'))+'\n')
    for r in trials:
        x=r['history'][-1];v=x['view'] or {}
        print(r['name'],r['reason'],len(r['far']),len([a for a in r['far'] if a['f']>=0]),r['far'][0]['f'] if r['far'] else None,round(x['v'],3),x['seen'],v.get('distance'),v.get('landing'))
