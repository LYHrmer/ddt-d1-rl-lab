"""Fit five independent short-horizon value differences for the WASM actor."""
import argparse
import json
from pathlib import Path

import numpy as np

from .train_split_value import forest


def rewards(a):
    failure=6.*a['failed']
    pose=-a['tilt']/.17-.35*a['peak']/.30-failure+.06*a['air']
    drive=(-a['rmse']/.16-.4*abs(a['debt'])/.04-a['reverse']/.016
           -.016*a['upward']+.10*a['air']-failure)
    return [pose,drive]


def advantages(arms):
    r=np.asarray([rewards(a) for a in arms]).reshape(2,3,2)
    # Compare wheel actions at fixed leg action. The posture score is the
    # mean tilt improvement across all three axle modes, with a failure cost.
    p=(r[1,:,0]-r[0,:,0]).mean()
    d=r[:,:,1]+.20*r[:,:,0]
    return np.r_[p,(d[:,1:]-d[:,:1]).ravel()]


def fit(out):
    labels=sum([json.loads((out/f'labels{i}.json').read_text()) for i in range(3)],[])
    labels.sort(key=lambda v:v['index'])
    if [t['index'] for t in labels]!=list(range(len(labels))):
        raise ValueError('Inconsistent shards')
    rows=[s for t in labels for s in t['samples']]
    x=np.array([r['x'] for r in rows])
    y=np.stack([advantages(r['arms']) for r in rows])
    flips=(y[:,1:3]*y[:,3:]<0)&(np.maximum(abs(y[:,1:3]),abs(y[:,3:]))>=.10)
    terminal=[r for r in rows if len({a['failed'] for a in r['arms']})>1]
    assert x.shape[1]==22 and np.isfinite(x).all() and np.isfinite(y).all()
    model={'version':1,'heads':[forest(x,y[:,j],True,84216+j)[:20] for j in range(5)]}
    report=dict(trials=len(labels),decisions=len(rows),branches=6*len(rows),terminal=len(terminal),
                high=(abs(y)>=.10).sum(axis=0).tolist(),flips=flips.sum(axis=0).tolist())
    print(report)
    report['inputs']=[t['c'] for t in labels]
    report['terminalExamples']=terminal
    for k,d in [('heads',model),('training',report)]:
        (out/f'{k}.json').write_text(json.dumps(d,allow_nan=False,separators=(',',':'))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    fit(p.parse_args().out)
