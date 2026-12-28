"""Estimate conditional axle values at two fixed horizons and at the true terminal state."""
import argparse
import json
from pathlib import Path

import numpy as np

from .train_split_value import forest


def utility(r,complete):
    # A short horizon that contains a terminal state is truncated there.
    # Delay the completion and active-step bonuses until the full episode.
    cost=(r['rmse']/.16+.18*abs(r['debt'])/.04+.30*r['reverse']/.016
          +.30*r['tilt']/.17+.35*r['peak']/.30+.018*r['upward'])
    if complete:
        return -cost-8.*(not r['passed'])+r['passed']*(.8*r['active']+1.5*(r['active']==4))
    return -cost+.09*r['air']-8.*(r['state'] not in ('','finish'))


def targets(s):
    values=np.asarray([[utility(a[h],h=='full') for a in s['arms']] for h in ('short','medium','full')])
    return (values[:,1:]-values[:,:1]).ravel()


def fit(out):
    trials=[r for k in ('labels','extra') for i in range(3)
            for r in json.loads((out/f'{k}{i}.json').read_text())]
    trials.sort(key=lambda t:t['index'])
    if [t['index'] for t in trials]!=list(range(318)):
        raise ValueError('Incomplete or duplicate training runs')
    rows=[s for t in trials for s in t['samples']]
    x=np.asarray([s['x'] for s in rows])
    y=np.stack([targets(s) for s in rows])
    assert x.shape[1]==26 and np.isfinite(x).all() and np.isfinite(y).all()
    # Equalise the signed target mass separately at every horizon and axle.
    heads=[forest(x,y[:,j],True,582047+j,balance=True)[:24] for j in range(6)]
    policy={'version':1,'heads':heads}
    large=abs(y)>=.1
    reversal=((y[:,:2]*y[:,4:])<0)&(large[:,:2]|large[:,4:])
    different=[s for s in rows if len({a['full']['passed'] for a in s['arms']})>1]
    active=[s for s in rows if len({a['full']['active'] for a in s['arms']})>1]
    report=dict(trajectories=len(trials),decisions=len(rows),branches=3*len(rows),
                shortComplete=sum(a['short']['period']==20 for s in rows for a in s['arms']),
                mediumComplete=sum(a['medium']['period']==60 for s in rows for a in s['arms']),
                outcomeChanged=len(different),activeChanged=len(active),
                reversal=reversal.sum(axis=0).tolist(),high=large.sum(axis=0).tolist())
    print(report)
    report['trials']=[dict(index=t['index'],c=t['c'],rows=[dict(ticks=s['ticks'],policy=s['policy'],
        differences=targets(s).tolist(),final=[a['full']['state'] for a in s['arms']]) for s in t['samples']])
        for t in trials]
    report['presets']=[t for t in trials if t['index'] in (5,75,97,125)]
    for name,data in [('heads',policy),('training',report)]:
        (out/f'{name}.json').write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    fit(p.parse_args().out)
