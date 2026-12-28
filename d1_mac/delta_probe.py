"""Off-policy causal check of Delta at fixed, unseen Chain decisions.

The first eligible decision is fixed by episode index before examining returns.
Keep the training continuation (Blend) so the gain target has the same meaning.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from .delta_cases import save, read_base, ROOT
from .delta_samples import NEUTRAL, ACTIONS, initial, road, advance, branch
from .fit_delta import reward
from .grip_delta import model, signatures, heads, predict, optimize


def schedule(work):
    for c in read_base(work,'blind'):
        i=c['index']
        if i%8 in (0,3) and c['prior_choices']:
            yield c,min((i//8)%4,len(c['prior_choices'])-1)


def prefix(c,k):
    s=initial(c)
    surface=road(c['domain'])
    start=c['prior_forecasts'][k][0]
    for i in range(start):
        advance(s,c,i,surface)
        if s.sensors.record.stop(s,i):
            raise ValueError('Truncated prefix')
    return s


def trial(job):
    c,k=job
    start=c['prior_forecasts'][k][0]
    surface=road(c['domain'])
    x,ref=branch(prefix(c,k),c,start,NEUTRAL,surface)
    net=model()
    choice=optimize(net,x)[0]
    teacher=ACTIONS[c['prior_choices'][k][2]]
    if tuple(x[-5:-2])!=teacher:
        raise ValueError('Parent proposal changed')
    opts=[NEUTRAL,teacher,choice]
    q,_,mu,std=predict(heads(net,x),opts,net['calibration'])
    cache={NEUTRAL:ref}
    items=[]
    for j,a in enumerate(opts):
        if a not in cache:
            state,r=branch(prefix(c,k),c,start,a,surface)
            if state!=x:
                raise ValueError('Unmatched counterfactual state')
            cache[a]=r
        u=cache[a]
        items.append(dict(row=u,gain=reward(u)-reward(ref),estimate=float(q[j]),
                          front=float(mu[j]),std=float(std[j])))
    if c['prior_forecasts'][k][3] and (k+1==len(c['prior_forecasts']) or
            c['prior_forecasts'][k+1][0]-start>=10):
        if abs(items[1]['row']['front_target']-c['prior_forecasts'][k][2])>1.e-8:
            raise ValueError('Failed reproduction')
    return dict(name=c['name'],tick=start,index=k,options=items)


def summarize(rows):
    result={}
    for i,key in enumerate(('neutral','chain','delta')):
        arms=[r['options'][i] for r in rows]
        changes=[a for a in arms if tuple(a['row']['action'])!=NEUTRAL]
        gain=np.array([a['gain'] for a in changes])
        estimates=np.array([a['estimate'] for a in changes])
        result[key]=dict(n=len(arms),changed=len(changes),
                         passed=sum(a['row']['state']=='finish' for a in arms),
                         active4=sum(a['row']['state']=='finish' and a['row']['active']==4 for a in arms),
                         improvement=int(sum(gain>.01)),worse=int(sum(gain<-.01)),
                         mean_gain=float(gain.mean()) if changes else None,
                         mean_estimate=float(estimates.mean()) if changes else None,
                         mae=float(abs(estimates-gain).mean()) if changes else None)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    sig=signatures()
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(trial,schedule(a.work)))
    if sig!=signatures():
        raise ValueError('Model changed')
    summary=summarize(rows)
    save(ROOT/'probe.json',dict(weights=sig,rows=rows,summary=summary))
    print(summary)
