"""Check the return estimate of every non-neutral Delta intervention on held-out runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .delta_cases import ROOT, save
from .delta_samples import initial, advance, road, branch, NEUTRAL, ACTIONS
from .grip_delta import Delta, Chain, signatures
from .delta_eval import read
from .fit_delta import reward


class Treatment(Delta):
    coast=False
    forced=None

    def choose_motor(self,state):
        if not self.coast:
            return super().choose_motor(state)
        k,q,j=Chain.choose_motor(self,state)
        self.context=tuple(map(float,(*state,*ACTIONS[k],q,j)))
        self.executed=NEUTRAL if self.forced is None else self.forced
        self.forced=None
        self.delta_action=self.executed
        return k,q,j


def measure(c,tick,a):
    s=initial(c)
    s.grip=Treatment()
    surface=road(c['domain'])
    for i in range(tick):
        advance(s,c,i,surface)
        if s.sensors.record.stop(s,i):
            raise ValueError('Prefix terminated early')
    return branch(s,c,tick,a,surface)


def pair(job):
    c,i=job
    choice=c['choices'][i]
    start,_,impulse,full=c['forecasts'][i]
    action=tuple(choice[10:13])
    x,left=measure(c,start,NEUTRAL)
    y,right=measure(c,start,action)
    if x!=y or tuple(x[-5:-2])!=ACTIONS[choice[2]]:
        raise ValueError('Prefix failed')
    # The realized impulse should match unless a new decision occurs
    # within the 200 ms window or the earlier trajectory terminated.
    if full and (i+1==len(c['choices']) or c['forecasts'][i+1][0]>=start+10):
        if abs(right['front_target']-impulse)>1.e-8:
            raise ValueError('Unmatched command')
    return dict(name=c['name'],index=i,tick=start,reference=left,treatment=right,
                estimate=choice[3],observed=reward(right)-reward(left))


def summarize(rows):
    changes=np.array([r['observed'] for r in rows])
    preds=np.array([r['estimate'] for r in rows])
    def passed(k):
        return np.array([r[k]['state']=='finish' for r in rows])
    a,b=passed('reference'),passed('treatment')
    def active(k):
        return passed(k)&np.array([r[k]['active']==4 for r in rows])
    return dict(n=len(rows),trips=len({r['name'] for r in rows}),
                better=int((changes>.01).sum()),worse=int((changes<-.01).sum()),
                observed=float(changes.mean()),estimate=float(preds.mean()),
                mae=float(abs(preds-changes).mean()),rescued=int((~a & b).sum()),
                lost=int((a & ~b).sum()),matched=int((a & b).sum()),
                active4=[int(active(k).sum()) for k in ('reference','treatment')])


def inputs():
    for stage in ('blind','confirm'):
        for r in read(stage):
            for i,c in enumerate(r['choices']):
                if tuple(c[10:13])!=NEUTRAL:
                    yield r,i


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    sig=signatures()
    with ProcessPoolExecutor(args.workers) as pool:
        results=[]
        for r in pool.map(pair,inputs()):
            results.append(r)
            if len(results)%32==0:
                print(len(results),flush=True)
    if sig!=signatures():
        raise ValueError('Changed policy')
    summary=summarize(results)
    save(ROOT/'interventions.json',dict(weights=sig,rows=results,summary=summary))
    print(summary)
